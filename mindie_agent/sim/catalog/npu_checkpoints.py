# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Curated Ascend NPU quantized checkpoints, msmodelslim parser, and metadata reader.

[Role]
  Provide ground-truth ``(canonical_model, hw_family) -> NpuCheckpointSpec``
  defaults mined from the live 165-repo Eco-Tech scan and vLLM Ascend tutorials
  with strict A2/A3 (INT8/INT4/C8) vs A5 (MXFP8/MXFP4/FP8) ISA separation and
  QuaRot-first priority, parse ``msmodelslim`` ``quant_model_description.json``
  maps into exact ``QuantSpec`` and per-tensor classifications. Resolve URLs
  and repository IDs against packaged descriptors and existing local metadata.

[Invariants]
  * Hardware generation constrains checkpoint precision and cache formats.
  * QuaRot ranks first among otherwise equivalent checkpoint candidates.
  * Local JSON metadata reads are bounded and propagate timeout errors.

[Side-Effect Policy]
  Read-only local metadata and packaged checkpoint data. No network I/O.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.parse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from sys import getsizeof
from types import MappingProxyType

from mindie_agent.sim.catalog.checkpoint_reader import (
    FP8_DEFAULT_BLOCK_SIZE as FP8_BLOCK_SIZE,
)
from mindie_agent.sim.catalog.checkpoint_reader import (
    MXFP_GROUP_SIZE,
    _arch_flags_for_checkpoint_map,
    _extract_native_float_dtype,
    _has_quant_config,
    _optional_record,
    classify_tensor_categories,
    curated_checkpoint_data,
    curated_default_rows,
    curated_weight_pattern_map,
    iter_json_object_items,
    list_curated_checkpoint_ids,
    lookup_curated_checkpoint,
    normalize_quant_tag_strict,
    quant_spec_from_checkpoint_map,
    read_hf_quantization_config,
    read_modelslim_description_file,
    read_modelslim_description_mapping,
    resolve_checkpoint_tensor_tag,
)
from mindie_agent.sim.catalog.checkpoint_reader import (
    TAG_SPEC_TABLE as _TAG_SPEC_TABLE,
)
from mindie_agent.sim.catalog.fleet import (
    ARCHITECTURE_PRESET_ALIASES,
    ARCHITECTURE_PRESET_CATALOG,
    CORE_CATALOG_ENTRIES,
    CORE_MODEL_ALIASES,
)
from mindie_agent.sim.ir.bindings import parse_dtype_code
from mindie_agent.sim.ir.cache_abi import KvChannelQuantization
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonValue, Slot
from mindie_agent.sim.schema.checkpoint import (
    CheckpointProvenance,
    CheckpointQuantMap,
    ModelScope,
    TensorQuantRule,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import (
    normalize_json,
    project_json,
    wire_array,
    wire_integer,
    wire_mapping,
)
from mindie_agent.sim.schema.model import LayerPlan
from mindie_agent.sim.schema.model_types import QuantSpec, merge_source

from .hardware_family import (
    _SUPPORTED_HW_FAMILIES as _SUPPORTED_HW_FAMILIES,
)
from .hardware_family import (
    normalize_hw_family as normalize_hw_family,
)
from .hf_config import canonical_kv_dtype, exact_quant_preset

DEFAULT_HTTP_TIMEOUT_S = 5.0
MAX_LOCAL_METADATA_BYTES = 50 * 1024 * 1024
_MAX_RETAINED_QUANT_CONFIG_BYTES = 256 * 1024 * 1024
CACHE_HASH_HEX_LEN = 16
CACHE_STEM_MAX_CHARS = 64
MIN_REPO_PATH_SEGMENTS = 2

MODELERS_PAGE_BASE = "https://modelers.cn/models"
MODELSCOPE_PAGE_BASE = "https://www.modelscope.cn/models"
HF_PAGE_BASE = "https://huggingface.co"

METADATA_FILENAMES: tuple[str, ...] = (
    "config.json", "quant_model_description.json", "quantize_config.json",
)
_SAFE_CACHE_RE = re.compile(r"[^A-Za-z0-9._-]+")
A2_A3_INT_ONLY_FAMILIES = frozenset({"a2", "a3"})
A2_A3_ALLOWED_WEIGHT_PRESETS = frozenset({
    "w8a8_dynamic", "w8a8", "w4a8_dynamic", "w4a8", "w4a4_dynamic", "w4a4",
    "int8", "int4", "bf16", "fp16", "float",
})
A2_A3_ALLOWED_KV_DTYPES = frozenset({"bf16", "fp16", "int8", "c8", "auto", ""})
A5_ONLY_QUANT_TOKENS = ("mxfp", "fp8", "fp4")

# attention_v1.py: AscendC8AttentionBackendImpl._nz_5d_view uses a 32-byte D0.
DENSE_C8_NZ_D0 = 32


def declared_kv_quant_tag(quant: QuantSpec, plan: LayerPlan) -> str:
    """Read a layer's cache recipe from its preset or checkpoint declaration."""
    source = dict(quant.source)
    if checkpoint_id := source.get("checkpoint"):
        checkpoint = lookup_curated_checkpoint(checkpoint_id)
        if checkpoint.present and checkpoint.value.cache_rule.scope == "target":
            native = plan.native_layer_id if plan.native_layer_id >= 0 else plan.index
            return checkpoint.value.cache_rule.kv_tag_for_layer(Slot.of(native))
    return source.get("kv_cache_tag", "")


def dense_c8_channel_quantization(
    plan: LayerPlan, kv_tag: str, compute_dtype: str, local_heads: int, block_size: int,
) -> Slot[tuple[KvChannelQuantization, KvChannelQuantization]]:
    """Per-plane bindings for the ModelSlim dense C8 attention method."""
    key_dim, value_dim = plan.head_dim, plan.v_head_dim or plan.head_dim
    if (plan.attention != "gqa" or plan.cache_kind == "none" or plan.indexer
            or kv_tag.lower() not in {"c8", "kv_c8"} or compute_dtype not in {"bf16", "fp16"}
            or any(dim % DENSE_C8_NZ_D0 for dim in (key_dim, value_dim, block_size))):
        return EMPTY_SLOT
    compute_code = parse_dtype_code(compute_dtype)
    return Slot.of((
        KvChannelQuantization((local_heads, key_dim), compute_code),
        KvChannelQuantization((local_heads, value_dim), compute_code),
    ))


ECO_TECH_REPOS: tuple[str, ...] = tuple(
    str(value) for value in wire_array(curated_checkpoint_data()["eco_tech_repos"], "invalid_eco_tech_repos")
)
_ECO_TECH_LOWER_INDEX: dict[str, str] = {repo.lower(): repo for repo in ECO_TECH_REPOS}

def _build_scanned_quant_patterns() -> dict[str, dict[str, tuple[str, ...]]]:
    """Load exact scanned ModelSlim weight patterns from packaged curated data."""
    out: dict[str, dict[str, tuple[str, ...]]] = {}
    for repo_id in list_curated_checkpoint_ids():
        pats = curated_weight_pattern_map(repo_id)
        if pats.present:
            out[repo_id] = pats.value
    return out


#: Packaged scanned ``quant_model_description.json`` pattern maps (66 ModelSlim repos).
SCANNED_QUANT_PATTERNS: dict[str, dict[str, tuple[str, ...]]] = _build_scanned_quant_patterns()


@dataclass(frozen=True)
class WeightTensorQuant:
    """Exact per-tensor or per-role quantization classification."""

    raw_tag: str
    weight_format: str
    activation_format: str
    ledger_format: str
    scale_format: str
    group_size: int
    is_quantized: bool
    matched_pattern: str
    category: str

    def to_dict(self) -> dict[str, JsonValue]:
        return {
            "raw_tag": self.raw_tag, "weight_format": self.weight_format,
            "activation_format": self.activation_format, "ledger_format": self.ledger_format,
            "scale_format": self.scale_format, "group_size": self.group_size,
            "is_quantized": self.is_quantized, "matched_pattern": self.matched_pattern,
            "category": self.category,
        }


@dataclass(frozen=True)
class NpuCheckpointSpec:
    """Curated open-source Ascend NPU checkpoint for one ``(model, hw_family)``."""

    canonical_model: str
    hw_family: str
    repo_id: str
    modelers_url: str
    modelscope_url: str
    quant_preset: str
    kv_cache_dtype: str = "bf16"
    indexer_kv_dtype: str = "bf16"
    hf_url: str = ""
    has_mtp_weights: bool = False
    has_dspark_weights: bool = False
    w8a8_repo_id: str = ""
    w4a8_repo_id: str = ""
    weight_patterns: tuple[tuple[str, tuple[str, ...]], ...] = ()
    alternatives: tuple[str, ...] = ()
    source_origin: str = "eco_tech_scan"
    notes: str = ""

    @property
    def uses_quarot(self) -> bool:
        return "quarot" in self.repo_id.lower()

    def weight_pattern_map(self) -> dict[str, tuple[str, ...]]:
        return {tag: patterns for tag, patterns in self.weight_patterns}

    def _curated_if_isa_compatible(self) -> Slot[CheckpointQuantMap]:
        curated = lookup_curated_checkpoint(self.repo_id)
        if not curated.present:
            return EMPTY_SLOT
        if normalize_hw_family(self.hw_family) in A2_A3_INT_ONLY_FAMILIES:
            # Use the same provenance key as build_quant_spec so the ISA
            # check and the default projection share the immutable result.
            curated_q = quant_spec_from_checkpoint_map(
                curated.value, checkpoint_url=self.modelers_url or self.modelscope_url or self.hf_url,
            )
            if _validate_quant_spec_for_hardware(Slot.of(curated_q), self.hw_family):
                return EMPTY_SLOT
        return curated

    def build_checkpoint_quant_map(
        self, *, base_config: Mapping[str, JsonValue] = MappingProxyType({}),
    ) -> CheckpointQuantMap:
        """Build a lossless ``CheckpointQuantMap`` from curated data or descriptor."""
        curated = self._curated_if_isa_compatible()
        if curated.present:
            if not curated.value.native_float_dtype and isinstance(base_config, Mapping):
                native = _extract_native_float_dtype(base_config)
                return replace(curated.value, native_float_dtype=native)
            return curated.value
        if self.weight_patterns:
            return read_modelslim_description_mapping(
                {tag: [*patterns] for tag, patterns in self.weight_patterns},
                checkpoint_id=self.repo_id,
                base_config=base_config,
            )
        if str(self.quant_preset or "").strip().lower() in {"", "bf16", "fp16", "float", "none"}:
            return read_hf_quantization_config(
                {}, checkpoint_id=self.repo_id, base_config=base_config,
            )
        return CheckpointQuantMap(
            provenance=CheckpointProvenance(
                checkpoint_id=self.repo_id,
                source_format="explicit_synthetic_preset",
                origin="explicit_synthetic_preset",
            ),
            native_float_dtype=_extract_native_float_dtype(base_config),
            model_quant_type=str(self.quant_preset).upper(),
        )

    def build_quant_spec(
        self, *, base_config: Mapping[str, JsonValue] = MappingProxyType({}),
    ) -> QuantSpec:
        """Build an exact ``QuantSpec`` backed by ``checkpoint_reader`` and curated data."""
        primary_url = self.modelers_url or self.modelscope_url or self.hf_url
        curated = self._curated_if_isa_compatible()
        if curated.present:
            return quant_spec_from_checkpoint_map(
                curated.value,
                base_config=base_config,
                checkpoint_url=primary_url,
            )
        if self.weight_patterns:
            parsed = parse_quant_model_description(
                {tag: [*patterns] for tag, patterns in self.weight_patterns}, base_config=base_config,
                checkpoint_repo=self.repo_id, checkpoint_url=primary_url,
            )
            return replace(
                parsed, kv_dtype=self.kv_cache_dtype or parsed.kv_dtype,
                index_dtype=self.indexer_kv_dtype or parsed.index_dtype,
            )
        return _quant_spec_from_preset(
            self.quant_preset, kv_dtype=self.kv_cache_dtype,
            index_dtype=self.indexer_kv_dtype, checkpoint_repo=self.repo_id,
            checkpoint_url=primary_url, base_config=base_config,
        )

    def to_dict(self) -> dict[str, JsonValue]:
        return {
            "canonical_model": self.canonical_model, "hw_family": self.hw_family,
            "repo_id": self.repo_id, "modelers_url": self.modelers_url,
            "modelscope_url": self.modelscope_url, "hf_url": self.hf_url,
            "quant_preset": self.quant_preset, "kv_cache_dtype": self.kv_cache_dtype,
            "indexer_kv_dtype": self.indexer_kv_dtype, "has_mtp_weights": self.has_mtp_weights,
            "has_dspark_weights": self.has_dspark_weights, "uses_quarot": self.uses_quarot,
            "w8a8_repo_id": self.w8a8_repo_id, "w4a8_repo_id": self.w4a8_repo_id,
            "weight_pattern_counts": {tag: len(pats) for tag, pats in self.weight_patterns},
            "alternatives": list(self.alternatives), "source_origin": self.source_origin,
            "notes": self.notes,
        }


@dataclass(frozen=True)
class CheckpointMetadataResult:
    """Zero-weight-download metadata resolution payload for local or remote specs."""

    spec_or_url: str
    source_kind: str
    repo_id: str
    canonical_model: str
    hw_family: str
    modelers_url: str
    modelscope_url: str
    hf_url: str
    config: Mapping[str, JsonValue]
    quant_model_description: Mapping[str, JsonValue]
    quantize_config: Mapping[str, JsonValue]
    quant_spec: Slot[QuantSpec]
    checkpoint: Slot[NpuCheckpointSpec]
    checkpoint_quant_map: Slot[CheckpointQuantMap] = EMPTY_SLOT
    from_cache: bool = False
    offline_fallback: bool = False
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, JsonValue]:
        return {
            "spec_or_url": self.spec_or_url, "source_kind": self.source_kind,
            "repo_id": self.repo_id, "canonical_model": self.canonical_model,
            "hw_family": self.hw_family, "modelers_url": self.modelers_url,
            "modelscope_url": self.modelscope_url, "hf_url": self.hf_url,
            "has_config": bool(self.config),
            "has_quant_model_description": bool(self.quant_model_description),
            "has_quantize_config": bool(self.quantize_config),
            "has_checkpoint_quant_map": self.checkpoint_quant_map.present,
            "quant_spec": self.quant_spec.value.to_dict() if self.quant_spec.present else JsonNull.NULL,
            "checkpoint": self.checkpoint.value.to_dict() if self.checkpoint.present else JsonNull.NULL,
            "from_cache": self.from_cache, "offline_fallback": self.offline_fallback,
            "warnings": list(self.warnings),
        }


def _repo_urls(repo_id: str) -> tuple[str, str, str]:
    owner = repo_id.split("/", 1)[0].lower() if "/" in repo_id else ""
    modelers = f"{MODELERS_PAGE_BASE}/{repo_id}" if owner == "eco-tech" else ""
    modelscope = f"{MODELSCOPE_PAGE_BASE}/{repo_id}" if repo_id else ""
    hf_owners = {
        "deepseek-ai", "google", "stepfun-ai", "qwen", "zai-org",
        "moonshotai", "minimaxai", "meta-llama", "tencent", "meituan-longcat",
    }
    return modelers, modelscope, (f"{HF_PAGE_BASE}/{repo_id}" if owner in hf_owners else "")


_ISA_FORMAT_KEYS = frozenset({
    "weight_format", "expert_weight_format", "activation_format", "kv_dtype",
})


def _collect_nested_isa_formats(obj: JsonValue, out: list[tuple[str, str]]) -> None:
    if isinstance(obj, Mapping):
        for key, value in obj.items():
            if key in _ISA_FORMAT_KEYS and isinstance(value, str) and value.strip():
                out.append((key, value.strip()))
            elif isinstance(value, (Mapping, tuple, list)):
                _collect_nested_isa_formats(value, out)
        return
    if isinstance(obj, (tuple, list)):
        if (
            len(obj) == 2
            and isinstance(obj[0], str)
            and obj[0] in _ISA_FORMAT_KEYS
            and isinstance(obj[1], str)
            and obj[1].strip()
        ):
            out.append((obj[0], obj[1].strip()))
            return
        for item in obj:
            if isinstance(item, (Mapping, tuple, list)):
                _collect_nested_isa_formats(item, out)


def _validate_quant_spec_for_hardware(
    qspec: Slot[QuantSpec],
    hw_family: str,
    *,
    strict: bool = False,
) -> tuple[str, ...]:
    if not qspec.present:
        return ()
    quant = qspec.value
    warns: list[str] = list(
        validate_quant_for_hardware(
            quant.name, hw_family, kv_cache_dtype=quant.kv_dtype, strict=strict,
        )
    )
    nested: list[tuple[str, str]] = [
        ("weight_format", quant.weight_format),
        ("expert_weight_format", quant.expert_weight_format),
        ("activation_format", quant.activation_format),
    ]
    _collect_nested_isa_formats(project_json(quant.category_overrides), nested)
    _collect_nested_isa_formats(project_json(quant.expert_quant_overrides), nested)
    if quant.layer_quant_overrides:
        _collect_nested_isa_formats(quant.layer_quant_overrides_dict(), nested)
    for key, fmt in nested:
        if not fmt:
            continue
        if key == "kv_dtype":
            warns.extend(
                validate_quant_for_hardware(
                    "bf16", hw_family, kv_cache_dtype=fmt, strict=strict,
                )
            )
        else:
            warns.extend(
                validate_quant_for_hardware(
                    fmt, hw_family, kv_cache_dtype="bf16", strict=strict,
                )
            )
    return tuple(dict.fromkeys(warns, True))


def validate_quant_for_hardware(
    quant_preset_or_tag: str,
    hw_family: str,
    *,
    kv_cache_dtype: str = "bf16",
    strict: bool = False,
) -> tuple[str, ...]:
    """Enforce A2/A3 INT8/INT4/C8-only vs A5 MXFP/FP8 hardware-ISA separation."""
    hw = normalize_hw_family(hw_family)
    warnings: list[str] = []
    if hw in A2_A3_INT_ONLY_FAMILIES:
        q_lower = str(quant_preset_or_tag or "").strip().lower()
        kv_lower = canonical_kv_dtype(str(kv_cache_dtype or ""))
        if "nvfp4" in q_lower or any(tok in q_lower for tok in A5_ONLY_QUANT_TOKENS):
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


def rank_checkpoint_candidates(
    candidates: Sequence[str],
    *,
    hw_family: str = "a5",
    prefer_quarot: bool = True,
    preferred_quant: str = "",
) -> tuple[str, ...]:
    """Rank checkpoint repo IDs for one ``(model, hw_family, bitwidth)`` with QuaRot first."""
    hw = normalize_hw_family(hw_family)
    pref = str(preferred_quant or "").strip().lower()

    def _score(repo: str) -> tuple[int, int, int, int, str]:
        lower = repo.lower()
        isa_pen = 1 if (hw in A2_A3_INT_ONLY_FAMILIES and any(t in lower for t in ("mxfp", "fp8"))) else 0
        quant_pen = 0 if (not pref or pref in lower) else 1
        quarot_pen = 0 if (prefer_quarot and "quarot" in lower) else 1
        c8_pen = 0 if "c8" in lower else 1
        return (isa_pen, quant_pen, quarot_pen, c8_pen, lower)

    unique = list(dict.fromkeys((str(c).strip() for c in candidates if str(c).strip()), True))
    return tuple(sorted(unique, key=_score))


def msmodelslim_quarot_guidance(
    hw_family: str = "a5", *, quant_preset: str = "",
) -> dict[str, JsonValue]:
    """Return structured ``msmodelslim`` QuaRot Hadamard outlier-rotation guidance."""
    hw = normalize_hw_family(hw_family)
    if hw in A2_A3_INT_ONLY_FAMILIES:
        recipe = quant_preset or "W4A8_DYNAMIC + C8 (INT8 Attn/Linear + INT4 Experts + INT8 KV)"
        algo = "QuaRot (Hadamard rotation) + W8A8_DYNAMIC/W4A8_DYNAMIC + C8 KV"
    elif hw == "a5":
        recipe = quant_preset or "W4A8_MXFP / W8A8_MXFP8 (MXFP8 Attn + MXFP4 Experts)"
        algo = "QuaRot (Hadamard rotation) + MXFP8/MXFP4 microscaling (group=32, E8M0)"
    else:
        recipe = quant_preset or "declared_hardware_quantization"
        algo = "declared_hardware_quantization"
    return {
        "hw_family": hw, "prefer_quarot": True,
        "recommended_algorithm": algo, "target_recipe": recipe,
        "rationale": (
            "QuaRot Hadamard rotation suppresses outlier channels and yields higher "
            "accuracy at the same bitwidth; prefer *-QuaRot Eco-Tech checkpoints "
            "or enable QuaRot in msmodelslim for uncataloged models."
        ),
    }


def _infer_pair_repo_ids(
    repo_id: str, quant_preset: str, alternatives: Sequence[str],
    w8a8_repo_id: str, w4a8_repo_id: str,
) -> tuple[str, str]:
    pool = rank_checkpoint_candidates((repo_id, *alternatives), hw_family="a3", prefer_quarot=True)
    w8, w4 = w8a8_repo_id, w4a8_repo_id
    for cand in pool:
        lower = cand.lower()
        if any(tok in lower for tok in ("mxfp", "310")):
            continue
        if not w4 and "w4a8" in lower:
            w4 = cand
        if not w8 and "w8a8" in lower:
            w8 = cand
    if not w8 and quant_preset in {"w8a8_dynamic", "w8a8"} and "mxfp" not in repo_id.lower():
        w8 = repo_id
    if not w4 and quant_preset in {"w4a8_dynamic", "w4a8"} and "mxfp" not in repo_id.lower():
        w4 = repo_id
    return w8, w4


def _ckpt(
    canonical_model: str, hw_family: str, repo_id: str, quant_preset: str, **opts: JsonValue,
) -> NpuCheckpointSpec:
    validate_quant_for_hardware(quant_preset, hw_family, strict=True)
    m_url, ms_url, hf_url = _repo_urls(repo_id)
    raw_pats = SCANNED_QUANT_PATTERNS.get(repo_id)
    alts = tuple(str(value) for value in wire_array(opts.get("alternatives", []), "invalid_alternatives"))
    w8, w4 = _infer_pair_repo_ids(
        repo_id, quant_preset, alts,
        str(opts.get("w8a8_repo_id") or ""), str(opts.get("w4a8_repo_id") or ""),
    )
    spec = NpuCheckpointSpec(
        canonical_model=canonical_model, hw_family=hw_family, repo_id=repo_id,
        modelers_url=m_url, modelscope_url=ms_url, hf_url=hf_url, quant_preset=quant_preset,
        has_mtp_weights=bool(opts.get("has_mtp_weights", False)),
        has_dspark_weights=bool(opts.get("has_dspark_weights", False)),
        w8a8_repo_id=w8, w4a8_repo_id=w4,
        weight_patterns=tuple(sorted(raw_pats.items())) if raw_pats else (),
        alternatives=alts,
        source_origin=str(opts.get("source_origin", "eco_tech_scan+serving_stack_tutorial")),
        notes=str(opts.get("notes", "")),
    )

    quant = spec.build_quant_spec()
    return replace(spec, kv_cache_dtype=quant.kv_dtype, indexer_kv_dtype=quant.index_dtype)


def _build_default_npu_checkpoints() -> dict[tuple[str, str], NpuCheckpointSpec]:
    registry: dict[tuple[str, str], NpuCheckpointSpec] = {}
    for model, hw, repo, preset, opts in curated_default_rows():
        registry[model, hw] = _ckpt(model, hw, repo, preset, **opts)
    return registry


_CURATED_MODEL_ALIASES = wire_mapping(curated_checkpoint_data()["model_aliases"], "curated_model_aliases_invalid")
_MODEL_ALIASES = {
    **{key.lower(): value for key, value in CORE_MODEL_ALIASES.items()},
    **{key.lower(): value for key, value in ARCHITECTURE_PRESET_ALIASES.items()},
    **{key: str(value) for key, value in _CURATED_MODEL_ALIASES.items()},
}
_KNOWN_MODELS = (set(CORE_CATALOG_ENTRIES) | set(ARCHITECTURE_PRESET_CATALOG)
                 | set(wire_mapping(curated_checkpoint_data()["default_checkpoints"], "invalid_default_checkpoints")))


def declared_parent_model(model_id: str) -> Slot[str]:
    """Return the full-body parent model key when a catalog entry declares one in curated aliases."""
    normalized = str(model_id).strip().lower()
    parent = _CURATED_MODEL_ALIASES.get(normalized)
    return Slot.of(parent) if isinstance(parent, str) and parent != normalized else EMPTY_SLOT


def normalize_model_key(model_id: str) -> str:
    """Resolve a catalog key, alias, or ``owner/repo`` checkpoint ID to a canonical model key."""
    text = model_id.strip()
    if not text:
        return ""
    repo_tail = text.rsplit("/", 1)[-1] if "/" in text else text
    for candidate in (text, repo_tail):
        lower = candidate.lower()
        if lower in _KNOWN_MODELS:
            return lower
        if lower in _MODEL_ALIASES:
            return _MODEL_ALIASES[lower]
    stripped = re.sub(
        r"(?:[-_](?:w\d+a\d+(?:c\d+)?(?:s|sc)?|mxfp\d*|mxfp|fp8|bf16|mtp|floatmtp|quarot|laos|pdmix|nopdmix|xllm|310p?|vllm|mindie|exp|terminus|speciale|0626|0731|0813|1017|0528|0324|0905|2507|it|instruct|pro))+$",
        "",
        repo_tail.lower(),
    )
    if stripped in _KNOWN_MODELS:
        return stripped
    if stripped in _MODEL_ALIASES:
        return _MODEL_ALIASES[stripped]
    for (canon, _hw), spec in DEFAULT_NPU_CHECKPOINTS.items():
        if spec.repo_id.lower() == text.lower() or any(alt.lower() == text.lower() for alt in spec.alternatives):
            return canon
    return repo_tail.lower()


def resolve_default_checkpoint(
    model_id: str, hw_family: str = "a5",
) -> Slot[NpuCheckpointSpec]:
    """Look up the curated default NPU checkpoint for ``(model_id, hw_family)``."""
    canon = normalize_model_key(model_id)
    hw = normalize_hw_family(hw_family)
    if hw not in _SUPPORTED_HW_FAMILIES:
        return EMPTY_SLOT
    return Slot.of(found) if (found := DEFAULT_NPU_CHECKPOINTS.get((canon, hw))) is not None else EMPTY_SLOT


def select_checkpoint_for_capacity(
    model_id: str,
    hw_family: str,
    *,
    w8a8_fits_hbm: bool = True,
    hbm_constrained: bool = False,
    long_context: bool = False,
) -> tuple[Slot[NpuCheckpointSpec], tuple[str, ...]]:
    """Select an ISA-valid checkpoint with capacity-driven ``w8a8 -> w4a8 + c8`` upgrade on A2/A3."""
    hw = normalize_hw_family(hw_family)
    base = resolve_default_checkpoint(model_id, hw_family=hw)
    if not base.present:
        return EMPTY_SLOT, ()
    notes: list[str] = []
    selected = base.value
    needs_w4a8 = hw in A2_A3_INT_ONLY_FAMILIES and (not w8a8_fits_hbm or hbm_constrained)
    if needs_w4a8 and selected.quant_preset in {"w8a8_dynamic", "w8a8"}:
        if selected.w4a8_repo_id:
            target_repo = selected.w4a8_repo_id
            m_url, ms_url, hf_url = _repo_urls(target_repo)
            raw_pats = SCANNED_QUANT_PATTERNS.get(target_repo)
            kv = "int8" if "c8" in target_repo.lower() else selected.kv_cache_dtype
            selected = replace(
                selected, repo_id=target_repo, modelers_url=m_url, modelscope_url=ms_url,
                hf_url=hf_url, quant_preset="w4a8_dynamic", kv_cache_dtype=kv,
                weight_patterns=tuple(sorted(raw_pats.items())) if raw_pats else (),
                notes=f"Capacity-upgraded {hw.upper()} from W8A8 ({selected.w8a8_repo_id}) to W4A8 ({target_repo})",
            )
            notes.append(f"capacity_upgrade_{hw}_w8a8_to_w4a8:{selected.w8a8_repo_id}->{target_repo}")
        else:
            notes.append(f"capacity_hint_{hw}_msmodelslim_quarot_w4a8")
    if hw in A2_A3_INT_ONLY_FAMILIES and long_context and selected.kv_cache_dtype == "bf16":
        selected = replace(selected, kv_cache_dtype="int8")
        notes.append(f"long_context_{hw}_kv_promoted_to_c8_int8")
    return Slot.of(selected), tuple(notes)


def list_model_checkpoints(model_id: str) -> dict[str, NpuCheckpointSpec]:
    """Return all curated ``hw_family -> NpuCheckpointSpec`` entries for one model."""
    canon = normalize_model_key(model_id)
    return {
        hw: DEFAULT_NPU_CHECKPOINTS[(canon, hw)]
        for hw in ("a2", "a3", "a5")
        if (canon, hw) in DEFAULT_NPU_CHECKPOINTS
    }


def lookup_eco_tech_repo(repo_or_name: str) -> Slot[str]:
    """Return the exact canonical ``Eco-Tech/<repo>`` casing if present in the 165-repo scan."""
    text = str(repo_or_name or "").strip()
    if not text:
        return EMPTY_SLOT
    lower = text.lower()
    if lower in _ECO_TECH_LOWER_INDEX:
        return Slot.of(_ECO_TECH_LOWER_INDEX[lower])
    return Slot.of(repo) if "/" not in text and (repo := _ECO_TECH_LOWER_INDEX.get(f"eco-tech/{lower}")) is not None else EMPTY_SLOT


def parse_quant_model_description(
    desc_mapping: Mapping[str, JsonValue],
    *,
    base_config: Mapping[str, JsonValue] = MappingProxyType({}),
    checkpoint_repo: str = "",
    checkpoint_url: str = "",
) -> QuantSpec:
    """Parse any ModelSlim ``quant_model_description.json`` into ``QuantSpec``."""
    if not isinstance(desc_mapping, Mapping):
        raise ModelingError("quant_model_description_requires_mapping")
    qmap = read_modelslim_description_mapping(
        desc_mapping,
        checkpoint_id=checkpoint_repo or "inline://modelslim",
        base_config=base_config,
    )
    return quant_spec_from_checkpoint_map(
        qmap, base_config=base_config, checkpoint_url=checkpoint_url,
    )


def _quant_spec_from_preset(
    preset: str, *, kv_dtype: str = "bf16", index_dtype: str = "bf16",
    checkpoint_repo: str = "", checkpoint_url: str = "", base_config: Mapping[str, JsonValue] = MappingProxyType({}),
) -> QuantSpec:
    from mindie_agent.sim.catalog.quant import quant_preset as resolve_catalog_preset

    key = str(preset).strip().lower().replace("-", "_")
    src = merge_source({
        "quant_method": key,
        **({"checkpoint": checkpoint_repo} if checkpoint_repo else {}),
        **({"checkpoint_url": checkpoint_url} if checkpoint_url else {}),
    })
    try:
        base_q = (QuantSpec(name="fp32", weight_format="fp32", activation_format="fp32",
                            expert_weight_format="fp32", native_format="fp32")
                  if key == "fp32" else exact_quant_preset(key, QuantSpec(name="bf16")) or resolve_catalog_preset(key))
    except ValueError as exc:
        raise ModelingError(f"checkpoint_quantization_preset_unknown:{checkpoint_repo}:{key}") from exc
    native = _extract_native_float_dtype(base_config) or base_q.native_format
    idx_dt = index_dtype or ("int8" if key == "fp8_dynamic+mxfp4_experts" else base_q.index_dtype)
    idx_scale = "fp8_e8m0" if "fp8" in idx_dt else ("fp16" if idx_dt == "int8" else "none")
    eff_kv = base_q.kv_dtype if key == "fp8_kv" else canonical_kv_dtype(kv_dtype or base_q.kv_dtype)
    if key in {"bf16", "fp16"}:
        return replace(
            base_q,
            weight_format=native if key == "bf16" else base_q.weight_format,
            activation_format=native if key == "bf16" else base_q.activation_format,
            expert_weight_format=native if key == "bf16" else base_q.expert_weight_format,
            kv_dtype=eff_kv, index_dtype=idx_dt, index_scale_dtype=idx_scale,
            native_format=native, source=src,
        )
    return replace(
        base_q, kv_dtype=eff_kv, index_dtype=idx_dt, index_scale_dtype=idx_scale,
        native_format=native, source=src,
    )


def _weight_quant_from_tag(
    raw_tag: str, *, matched_pattern: str, category: str, native_format: str,
) -> WeightTensorQuant:
    spec = _TAG_SPEC_TABLE[normalize_quant_tag_strict(raw_tag)]
    is_q = bool(spec["is_quantized"])
    wf = str(spec["weight_format"]) if is_q else native_format
    af = str(spec["activation_format"]) if is_q else native_format
    ledger = str(spec["ledger_format"]) if is_q else ("FP32" if native_format == "fp32" else "BF16")
    group = wire_integer(spec["expert_block"] if wf in {"mxfp4", "int4"} else spec["weight_block"][1], "invalid_expert_block")
    return WeightTensorQuant(
        raw_tag=str(raw_tag).upper(), weight_format=wf, activation_format=af,
        ledger_format=ledger, scale_format=str(spec["scale_format"]),
        group_size=group if is_q else 0, is_quantized=is_q,
        matched_pattern=matched_pattern, category=category,
    )


_FLOAT_WEIGHT_TOKENS = frozenset({"bf16", "bfloat16", "fp16", "float16", "fp32", "float32"})
_EXPERT_ROLE_FAMILIES = frozenset({"routed_expert", "dspark_routed_expert"})


def _classify_from_quant_spec(
    role_name: str, quant: QuantSpec, *, native_format: str,
) -> WeightTensorQuant:
    resolved = quant.for_category(role_name)
    wf = str(resolved.format_for(role_name) or native_format).lower()
    af = str(resolved.activation_format or native_format).lower()
    sf = str(resolved.scale_format or "none").lower()
    is_expert = role_name.split(".", 1)[0] in _EXPERT_ROLE_FAMILIES
    wb_col = int(resolved.weight_block[1] if len(resolved.weight_block) > 1 else 0)
    group = int(resolved.expert_block or wb_col or 0) if is_expert else wb_col
    if wf in _FLOAT_WEIGHT_TOKENS:
        return WeightTensorQuant("FLOAT", wf, wf, "FP32" if "32" in wf else "BF16", "none", 0, False, f"quant_spec:{role_name}", role_name)
    if wf in {"mxfp4", "fp4", "fp4_e2m1"}:
        mx_group = group or int(resolved.expert_block or MXFP_GROUP_SIZE)
        tag = "W4A4_MXFP4" if af in {"fp4", "fp4_e2m1"} else "W4A8_MXFP"
        return WeightTensorQuant(tag, "mxfp4", af, "MXFP4", "fp8_e8m0", mx_group, True, f"quant_spec:{role_name}", role_name)
    if wf in {"fp8", "fp8_e4m3", "fp8_e5m2"}:
        w_canon = "fp8_e5m2" if wf == "fp8_e5m2" else "fp8_e4m3"
        is_mx = sf in {"fp8_e8m0", "ue8m0"} and group == MXFP_GROUP_SIZE
        eff_group = group or (MXFP_GROUP_SIZE if is_mx else FP8_BLOCK_SIZE)
        return WeightTensorQuant("W8A8_MXFP8" if is_mx else "FP8_DYNAMIC", w_canon, af, "MXFP8" if is_mx else "FP8", sf, eff_group, True, f"quant_spec:{role_name}", role_name)
    s_eff = sf if sf not in {"", "none"} else native_format
    if af in _FLOAT_WEIGHT_TOKENS and not s_eff:
        raise ModelingError(f"checkpoint_weight_scale_dtype_required:{role_name}")
    if wf in {"int4", "w4a8", "w4a16"}:
        if af in _FLOAT_WEIGHT_TOKENS:
            return WeightTensorQuant("W4A16", "int4", af, "W4A16", s_eff, group or 1, True, f"quant_spec:{role_name}", role_name)
        return WeightTensorQuant("W4A8_DYNAMIC", "int4", "int8", "W4A8", sf if sf not in {"", "none"} else "fp32", group or 1, True, f"quant_spec:{role_name}", role_name)
    if af in _FLOAT_WEIGHT_TOKENS:
        return WeightTensorQuant("W8A16", "int8", af, "W8A16", s_eff, group or 1, True, f"quant_spec:{role_name}", role_name)
    return WeightTensorQuant("W8A8_DYNAMIC", "int8", "int8", "W8A8", sf if sf not in {"", "none"} else "fp32", wb_col or 1, True, f"quant_spec:{role_name}", role_name)


_TENSOR_LAYER_RE = re.compile(
    r"(?:^|\.)(?:layers|mtp|blocks|resblocks|proj|deepstack_merger_list)\.(\d+)(?=\.|$)"
)
_TENSOR_EXPERT_RE = re.compile(r"(?:^|\.)experts\.(\d+)(?=\.|$)")


def _infer_tensor_coords(tensor_path: str) -> tuple[ModelScope, Slot[int], Slot[int]]:
    lower = tensor_path.lower()
    parts = set(lower.split("."))
    if (
        lower.startswith("mtp.")
        or ".mtp." in lower
        or ".mtp_block." in lower
        or "mtp" in parts
        or "mtp_block" in parts
        or "shared_head" in parts
    ):
        scope: ModelScope = "draft"
    elif "vision_tower" in parts or "vision_model" in parts or "visual" in parts:
        scope = "vision"
    elif (
        "mm_projector" in parts
        or "multi_modal_projector" in parts
        or "merger" in parts
        or "aligner" in parts
        or ".deepstack_merger_list." in lower
    ):
        scope = "projector"
    else:
        scope = "target"
    layer_m = _TENSOR_LAYER_RE.search(lower)
    expert_m = _TENSOR_EXPERT_RE.search(lower)
    return (
        scope,
        Slot.of(int(layer_m.group(1))) if layer_m is not None else EMPTY_SLOT,
        Slot.of(int(expert_m.group(1))) if expert_m is not None else EMPTY_SLOT,
    )


def _weight_quant_from_rule(
    rule: TensorQuantRule, *, matched_pattern: str, category: str, native_format: str,
) -> WeightTensorQuant:
    raw_tag = str(rule.raw_tag).upper()
    wf = str(rule.weight_dtype).strip().lower()
    af = str(rule.activation_dtype or rule.weight_dtype or native_format).strip().lower()
    is_q = wf not in _FLOAT_WEIGHT_TOKENS and raw_tag != "FLOAT"
    sf = str(rule.scale_dtype or "none").strip().lower() if is_q else "none"
    group = int(rule.group_size[-1]) if (is_q and rule.group_size) else 0
    if not is_q:
        ledger = "FP32" if "32" in wf else "BF16"
    elif wf in {"mxfp4", "fp4", "fp4_e2m1"}:
        ledger = "MXFP4"
    elif wf in {"fp8", "fp8_e4m3", "fp8_e5m2"}:
        ledger = "MXFP8" if (sf in {"fp8_e8m0", "ue8m0"} and group == MXFP_GROUP_SIZE) else "FP8"
    elif wf in {"int4", "w4a8", "w4a16"}:
        if af in _FLOAT_WEIGHT_TOKENS:
            ledger = "W4A16"
        elif af in {"int4", "fp4", "fp4_e2m1"}:
            ledger = "W4A4"
        else:
            ledger = "W4A8"
    elif wf in {"int8", "w8a8", "w8a16"}:
        ledger = "W8A16" if af in _FLOAT_WEIGHT_TOKENS else "W8A8"
    else:
        ledger = raw_tag
    return WeightTensorQuant(
        raw_tag=raw_tag, weight_format=wf, activation_format=af,
        ledger_format=ledger, scale_format=sf,
        group_size=group, is_quantized=is_q,
        matched_pattern=matched_pattern, category=category,
    )


def _resolve_checkpoint_rule(qmap: CheckpointQuantMap, tensor_path: str) -> tuple[Slot[str], Slot[TensorQuantRule]]:
    """Resolve ``(exception_or_ignored_tag, matched_TensorQuantRule)`` preserving full HF rule fields."""
    raw = str(tensor_path or "").strip()
    if not raw:
        return EMPTY_SLOT, EMPTY_SLOT
    mod_path = raw[:-len(".weight")] if raw.endswith(".weight") else raw
    scope, layer_id, expert_id = _infer_tensor_coords(mod_path)
    layer = layer_id
    expert = expert_id
    candidates = (mod_path, raw) if mod_path != raw else (mod_path,)
    for candidate in candidates:
        exc = qmap.resolve_exception_or_ignored(
            candidate, scope=scope, source_native_layer_id=layer, expert_id=expert,
        )
        if exc.found:
            return Slot.of(exc.value), EMPTY_SLOT
    for pat in qmap.ignored_modules:
        if pat.startswith("re:"):
            expr = pat[len("re:"):]
            if expr and any(re.search(expr, candidate) is not None for candidate in candidates):
                return Slot.of("FLOAT"), EMPTY_SLOT
    for candidate in candidates:
        for rule in qmap.rules:
            if rule.matches(
                candidate, scope=scope, source_native_layer_id=layer, expert_id=expert,
            ):
                return EMPTY_SLOT, Slot.of(rule)
    if qmap.source_format == "hf_quantization_config":
        for rule in qmap.rules:
            if rule.pattern.startswith("re:"):
                expr = rule.pattern[len("re:"):]
                if expr and any(re.search(expr, candidate) is not None for candidate in candidates):
                    return EMPTY_SLOT, Slot.of(rule)
        if "experts" in set(mod_path.lower().split(".")):
            for rule in qmap.rules:
                if rule.pattern == "*.experts.*":
                    return EMPTY_SLOT, Slot.of(rule)
        for rule in qmap.rules:
            if rule.pattern == "*":
                return EMPTY_SLOT, Slot.of(rule)
    return EMPTY_SLOT, EMPTY_SLOT


def classify_weight_tensor_quant(
    tensor_or_role_name: str,
    desc_or_quant_spec: Mapping[str, JsonValue] | NpuCheckpointSpec | QuantSpec | CheckpointQuantMap,
    *,
    native_format: str = "bf16",
) -> WeightTensorQuant:
    """Resolve the exact weight/activation/ledger dtype for one tensor key or role name."""
    name = str(tensor_or_role_name or "").strip()
    if isinstance(desc_or_quant_spec, CheckpointQuantMap):
        has_mla, has_kda, _ = _arch_flags_for_checkpoint_map(desc_or_quant_spec)
        cats = classify_tensor_categories(name, has_mla=has_mla, has_kda=has_kda)
        cat = cats[0] if cats else name
        eff_native = desc_or_quant_spec.native_float_dtype or native_format
        exc_tag, matched_rule = _resolve_checkpoint_rule(desc_or_quant_spec, name)
        if exc_tag.present:
            return _weight_quant_from_tag(
                exc_tag.value, matched_pattern=name, category=cat, native_format=eff_native,
            )
        if matched_rule.present:
            if matched_rule.value.weight_dtype:
                return _weight_quant_from_rule(
                    matched_rule.value, matched_pattern=name, category=cat, native_format=eff_native,
                )
            return _weight_quant_from_tag(
                matched_rule.value.raw_tag, matched_pattern=name, category=cat, native_format=eff_native,
            )
        raw_tag = resolve_checkpoint_tensor_tag(desc_or_quant_spec, name)
        if raw_tag.present:
            return _weight_quant_from_tag(
                raw_tag.value, matched_pattern=name, category=cat, native_format=eff_native,
            )
        qspec = quant_spec_from_checkpoint_map(desc_or_quant_spec)
        return _classify_from_quant_spec(cat, qspec, native_format=native_format)
    if isinstance(desc_or_quant_spec, NpuCheckpointSpec):
        curated = desc_or_quant_spec._curated_if_isa_compatible()
        if curated.present:
            return classify_weight_tensor_quant(name, curated.value, native_format=native_format)
        if desc_or_quant_spec.weight_patterns:
            desc: dict[str, JsonValue] = {tag: [*patterns] for tag, patterns in desc_or_quant_spec.weight_patterns}
            return classify_weight_tensor_quant(name, desc, native_format=native_format)
        return _classify_from_quant_spec(name, desc_or_quant_spec.build_quant_spec(), native_format=native_format)
    if isinstance(desc_or_quant_spec, QuantSpec):
        cats = classify_tensor_categories(name, has_mla=True, has_kda=True)
        return _classify_from_quant_spec(cats[0] if cats else name, desc_or_quant_spec, native_format=native_format)
    qmap = read_modelslim_description_mapping(desc_or_quant_spec)
    return classify_weight_tensor_quant(name, qmap, native_format=native_format)


def checkpoint_cache_dir(cache_dir: Slot[str | Path] = EMPTY_SLOT) -> Path:
    """Return isolated checkpoint metadata cache root honoring XDG/MINDIE/HOME env vars."""
    if cache_dir.present:
        return Path(cache_dir.value).expanduser()
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    if xdg:
        return Path(xdg).expanduser() / "mindie-sim" / "checkpoints"
    mindie_data = os.environ.get("MINDIE_DATA_HOME", "").strip()
    if mindie_data:
        return Path(mindie_data).expanduser() / "cache" / "mindie-sim" / "checkpoints"
    home = os.environ.get("HOME", "").strip()
    return (Path(home).expanduser() if home else Path.home()) / ".cache" / "mindie-sim" / "checkpoints"


def _cache_file_for(identifier: str, cache_root: Path) -> Path:
    safe = _SAFE_CACHE_RE.sub("_", identifier.strip().strip("/"))
    digest = hashlib.sha256(identifier.encode("utf-8")).hexdigest()[:CACHE_HASH_HEX_LEN]
    stem = f"{safe[:CACHE_STEM_MAX_CHARS]}_{digest}" if safe else digest
    return cache_root / f"{stem}.json"


def _read_local_json_bounded(path: Path) -> Slot[dict[str, JsonValue]]:
    try:
        with path.open("rb") as stream:
            blob = stream.read(MAX_LOCAL_METADATA_BYTES + 1)
    except FileNotFoundError:
        if path.is_symlink():
            raise ModelingError(f"checkpoint_metadata_unreadable:{path.name}:dangling_symlink") from None
        return EMPTY_SLOT
    except TimeoutError:
        raise
    except OSError as exc:
        raise ModelingError(f"checkpoint_metadata_unreadable:{path.name}:{type(exc).__name__}") from exc
    if len(blob) > MAX_LOCAL_METADATA_BYTES:
        raise ModelingError(f"checkpoint_metadata_exceeds_50MiB:{path.name}")
    try:
        declared: JsonValue = json.loads(blob)
        raw = normalize_json(declared)
    except ValueError as exc:
        raise ModelingError(f"checkpoint_metadata_json_invalid:{path.name}:{exc}") from exc
    if not isinstance(raw, dict):
        raise ModelingError(f"checkpoint_metadata_requires_object:{path.name}")
    return Slot.of(raw)


def _parse_repository_id(identifier: str) -> str:
    if identifier.startswith(("http://", "https://")):
        parsed = urllib.parse.urlparse(identifier)
        parts = parsed.path.strip("/").split("/")
        if parts[0] == "models" and parsed.hostname in {"modelers.cn", "modelscope.cn", "www.modelscope.cn"}:
            parts = parts[1:]
        identifier = "/".join(parts[:MIN_REPO_PATH_SEGMENTS])
    curated = lookup_curated_checkpoint(identifier)
    if curated.present:
        return curated.value.provenance.checkpoint_id
    return lookup_eco_tech_repo(identifier).value_or(identifier)


def lookup_registered_checkpoint(repo_id: str, hw_family: str) -> Slot[NpuCheckpointSpec]:
    """Find an exact repository and hardware family registry row."""
    hw = normalize_hw_family(hw_family)
    found = next((spec for spec in DEFAULT_NPU_CHECKPOINTS.values()
                 if spec.hw_family == hw and spec.repo_id.casefold() == repo_id.casefold()), None)
    return Slot.of(found) if found is not None else EMPTY_SLOT


def _infer_offline_spec_for_repo(
    repo_id: str, hw_family: str,
) -> tuple[Slot[NpuCheckpointSpec], Slot[QuantSpec], Slot[CheckpointQuantMap], tuple[str, ...]]:
    hw = normalize_hw_family(hw_family)
    matched_spec = lookup_registered_checkpoint(repo_id, hw)
    curated = lookup_curated_checkpoint(repo_id)
    if curated.present:
        m_url, ms_url, hf_url = _repo_urls(repo_id)
        qspec = quant_spec_from_checkpoint_map(curated.value, checkpoint_url=m_url or ms_url or hf_url)
        warnings = _validate_quant_spec_for_hardware(Slot.of(qspec), hw)
        if not warnings or not matched_spec.present or matched_spec.value.hw_family != hw:
            return matched_spec, Slot.of(qspec), curated, warnings
    if matched_spec.present:
        qspec = matched_spec.value.build_quant_spec()
        return (
            matched_spec, Slot.of(qspec), Slot.of(matched_spec.value.build_checkpoint_quant_map()),
            _validate_quant_spec_for_hardware(Slot.of(qspec), hw),
        )
    return EMPTY_SLOT, EMPTY_SLOT, EMPTY_SLOT, (f"checkpoint_quantization_unresolved:{repo_id}:{hw}",)


def _standalone_quant_config(qcfg: Mapping[str, JsonValue]) -> Slot[dict[str, JsonValue]]:
    """Normalize a standalone ``quantize_config.json`` mapping for HF quant parsing."""
    if not qcfg:
        return EMPTY_SLOT
    out = dict(qcfg)
    if "group_size" not in out and out.get("q_group_size") is not None:
        out["group_size"] = out["q_group_size"]
    if "bits" not in out and out.get("w_bit") is not None:
        out["bits"] = out["w_bit"]
    if not out.get("quant_method") and any(
        k in out for k in ("bits", "w_bit", "group_size", "q_group_size", "sym", "desc_act", "zero_point")
    ):
        out["quant_method"] = "awq" if ("zero_point" in out or "w_bit" in out or "q_group_size" in out) else "gptq"
    return Slot.of(out) if out.get("quant_method") else EMPTY_SLOT


def _quant_config_value_bytes(value: JsonValue) -> int:
    size = getsizeof(value)
    if isinstance(value, dict):
        size += sum(getsizeof(key) + _quant_config_value_bytes(item) for key, item in value.items())
    elif isinstance(value, (list, tuple)):
        size += sum(_quant_config_value_bytes(item) for item in wire_array(value, "quant_config_array_invalid"))
    return size


def _stream_standalone_quant_config(path: Path) -> Slot[dict[str, JsonValue]]:
    """Read standalone quant metadata while bounding the retained decoded object."""
    if not path.exists() and not path.is_symlink():
        return EMPTY_SLOT
    items, _digest = iter_json_object_items(path)
    out: dict[str, JsonValue] = {}
    retained = 0
    for key, value in items:
        if key in out:
            retained -= getsizeof(key) + _quant_config_value_bytes(out[key])
        retained += getsizeof(key) + _quant_config_value_bytes(value)
        if retained + getsizeof(out) > _MAX_RETAINED_QUANT_CONFIG_BYTES:
            raise ModelingError(f"checkpoint_quant_config_retained_size_exceeded:{path.name}")
        out[key] = value
    return Slot.of(out)


def _resolve_local_checkpoint(path: Path, hw_family: str) -> CheckpointMetadataResult:
    hw = normalize_hw_family(hw_family)
    base_dir = path if path.is_dir() else path.parent
    cfg = _read_local_json_bounded(path if path.is_file() and path.name == "config.json" else base_dir / "config.json").value_or({})
    desc_path = path if path.is_file() and "quant_model_description" in path.name else base_dir / "quant_model_description.json"
    qcfg = _stream_standalone_quant_config(path if path.is_file() and path.name == "quantize_config.json" else base_dir / "quantize_config.json")
    standalone_q = _standalone_quant_config(qcfg.value) if qcfg.present else EMPTY_SLOT
    if qcfg.present and not standalone_q.present:
        raise ModelingError(f"checkpoint_quantization_invalid:{base_dir.name}:quantize_config.json")
    repo_label = base_dir.name
    canon = normalize_model_key(repo_label)
    desc: dict[str, JsonValue] = {}
    qmap: Slot[CheckpointQuantMap] = EMPTY_SLOT
    if desc_path.is_file():
        qmap = Slot.of(read_modelslim_description_file(
            desc_path, checkpoint_id=f"local://{repo_label or desc_path.stem}", base_config=cfg,
        ))
        qspec: Slot[QuantSpec] = Slot.of(quant_spec_from_checkpoint_map(qmap.value, base_config=cfg))
        if desc_path.stat().st_size <= MAX_LOCAL_METADATA_BYTES:
            desc = _read_local_json_bounded(desc_path).value_or({})
    elif _has_quant_config(cfg):
        qmap = Slot.of(read_hf_quantization_config(
            cfg, checkpoint_id=f"local://{repo_label or 'checkpoint'}",
        ))
        qspec = Slot.of(quant_spec_from_checkpoint_map(qmap.value, base_config=cfg))
    elif standalone_q.present:
        qmap = Slot.of(read_hf_quantization_config(
            standalone_q.value,
            checkpoint_id=f"local://{repo_label or 'checkpoint'}",
            base_config=cfg,
            descriptor_path="quantize_config.json",
        ))
        qspec = Slot.of(quant_spec_from_checkpoint_map(qmap.value, base_config=cfg))
    else:
        qspec = EMPTY_SLOT
        if cfg:
            qmap = Slot.of(read_hf_quantization_config(cfg, checkpoint_id=f"local://{repo_label or 'checkpoint'}"))
            qspec = Slot.of(quant_spec_from_checkpoint_map(qmap.value, base_config=cfg))

    warns = _validate_quant_spec_for_hardware(qspec, hw)
    return CheckpointMetadataResult(
        spec_or_url=str(path), source_kind="local_dir" if path.is_dir() else "local_file",
        repo_id=repo_label, canonical_model=canon, hw_family=hw,
        modelers_url="", modelscope_url="", hf_url="", config=cfg,
        quant_model_description=desc, quantize_config=qcfg.value_or({}),
        quant_spec=qspec, checkpoint=EMPTY_SLOT, checkpoint_quant_map=qmap, warnings=warns,
    )


def _build_metadata_result(
    raw: str, source_kind: str, repo_id: str, hw: str,
    cfg: Mapping[str, JsonValue], desc: Mapping[str, JsonValue], qcfg: Mapping[str, JsonValue],
    *, from_cache: bool = False, offline_fallback: bool = False, warnings: Sequence[str] = (),
) -> CheckpointMetadataResult:
    m_url, ms_url, hf_url = _repo_urls(repo_id)
    ckpt, fallback_q, fallback_qmap, isa_warns = _infer_offline_spec_for_repo(repo_id, hw)
    if desc:
        qmap: Slot[CheckpointQuantMap] = Slot.of(read_modelslim_description_mapping(
            desc, checkpoint_id=repo_id or "remote://modelslim", base_config=cfg,
        ))
        qspec = Slot.of(quant_spec_from_checkpoint_map(
            qmap.value, base_config=cfg, checkpoint_url=m_url or ms_url or hf_url,
        ))
    elif _has_quant_config(cfg):
        qmap = Slot.of(read_hf_quantization_config(cfg, checkpoint_id=repo_id or "remote://hf"))
        qspec = Slot.of(quant_spec_from_checkpoint_map(
            qmap.value, base_config=cfg, checkpoint_url=m_url or ms_url or hf_url,
        ))
    elif (standalone_q := _standalone_quant_config(qcfg)).present:
        qmap = Slot.of(read_hf_quantization_config(
            standalone_q.value,
            checkpoint_id=repo_id or "remote://hf",
            base_config=cfg,
            descriptor_path="quantize_config.json",
        ))
        qspec = Slot.of(quant_spec_from_checkpoint_map(
            qmap.value, base_config=cfg, checkpoint_url=m_url or ms_url or hf_url,
        ))
    elif cfg and not ckpt.present:
        qmap = Slot.of(read_hf_quantization_config(cfg, checkpoint_id=repo_id or "remote://hf"))
        qspec = Slot.of(quant_spec_from_checkpoint_map(
            qmap.value, base_config=cfg, checkpoint_url=m_url or ms_url or hf_url,
        ))
    else:
        qmap = fallback_qmap
        qspec = fallback_q
    all_warns = list(warnings)
    all_warns.extend(_validate_quant_spec_for_hardware(qspec, hw) if qspec.present else isa_warns)
    return CheckpointMetadataResult(
        spec_or_url=raw, source_kind=source_kind, repo_id=repo_id,
        canonical_model=normalize_model_key(repo_id), hw_family=hw,
        modelers_url=m_url, modelscope_url=ms_url, hf_url=hf_url,
        config=dict(cfg), quant_model_description=dict(desc), quantize_config=dict(qcfg),
        quant_spec=qspec, checkpoint=ckpt, checkpoint_quant_map=qmap,
        from_cache=from_cache, offline_fallback=offline_fallback,
        warnings=tuple(dict.fromkeys(all_warns, True)),
    )


def resolve_checkpoint_metadata(
    spec_or_url: str | Path,
    *,
    hw_family: str = "a5",
    timeout_s: float = DEFAULT_HTTP_TIMEOUT_S,
    allow_network: bool = False,
    cache_dir: Slot[str | Path] = EMPTY_SLOT,
) -> CheckpointMetadataResult:
    """Resolve local or packaged metadata, treating URLs as repository identifiers.

    ``allow_network`` and ``timeout_s`` remain accepted for existing callers.
    """
    hw = normalize_hw_family(hw_family)
    if isinstance(spec_or_url, Path):
        return _resolve_local_checkpoint(spec_or_url.expanduser(), hw)
    raw = str(spec_or_url or "").strip()
    if not raw:
        raise ModelingError("checkpoint_spec_empty")
    local_probe = Path(raw).expanduser()
    if local_probe.exists():
        return _resolve_local_checkpoint(local_probe, hw)
    if "/" not in raw:
        ckpt = resolve_default_checkpoint(raw, hw_family=hw)
        if not ckpt.present:
            raise ModelingError(f"checkpoint_model_unknown:{raw}")
        repo_id = ckpt.value.repo_id
    else:
        repo_id = _parse_repository_id(raw)

    cache_root = checkpoint_cache_dir(cache_dir)
    cache_path = _cache_file_for(repo_id, cache_root)
    cached = _read_local_json_bounded(cache_path)
    if not cached.present and raw != repo_id and "/" in raw and not raw.startswith(("http://", "https://")):
        cached = _read_local_json_bounded(_cache_file_for(raw, cache_root))
    if cached.present:
        return _build_metadata_result(
            raw, "cache", repo_id, hw, _optional_record(cached.value.get("config", JsonNull.NULL)),
            _optional_record(cached.value.get("quant_model_description", JsonNull.NULL)),
            _optional_record(cached.value.get("quantize_config", JsonNull.NULL)),
            from_cache=True,
        )
    warnings = ("network_disabled_using_builtin_registry",) if allow_network else ()
    return _build_metadata_result(
        raw, "builtin_registry", repo_id, hw, {}, {}, {},
        offline_fallback="/" in raw, warnings=warnings,
    )


DEFAULT_NPU_CHECKPOINTS: dict[tuple[str, str], NpuCheckpointSpec] = _build_default_npu_checkpoints()


fetch_checkpoint_metadata = resolve_checkpoint_metadata


__all__ = [
    "DEFAULT_HTTP_TIMEOUT_S", "MAX_LOCAL_METADATA_BYTES",
    "A2_A3_INT_ONLY_FAMILIES", "A2_A3_ALLOWED_WEIGHT_PRESETS", "A2_A3_ALLOWED_KV_DTYPES",
    "ECO_TECH_REPOS", "SCANNED_QUANT_PATTERNS", "DEFAULT_NPU_CHECKPOINTS",
    "WeightTensorQuant", "NpuCheckpointSpec", "CheckpointMetadataResult",
    "normalize_hw_family", "normalize_model_key", "validate_quant_for_hardware",
    "rank_checkpoint_candidates", "msmodelslim_quarot_guidance",
    "resolve_default_checkpoint", "select_checkpoint_for_capacity",
    "list_model_checkpoints", "lookup_eco_tech_repo",
    "parse_quant_model_description", "classify_weight_tensor_quant",
    "checkpoint_cache_dir", "resolve_checkpoint_metadata", "fetch_checkpoint_metadata",
]
