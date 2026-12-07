# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Runtime/model feature projection for the canonical prediction frontend.

[Role]
  Normalise ``Runtime``/``ParallelSpec``/``QuantSpec`` into the immutable
  ``FeatureConfig`` used by frontend lowering and operator analysis.  Project
  only declared source, normalisation, capture and parallel facts.

[Invariants]
  * Every field is derived from the existing runtime/model records; this is
    not a second user-facing schema.
  * Metadata carries only explicitly parsed source facts, never defaults,
    width guesses, measured supply records or model-name branches.
  * Two identical declarations project to equal immutable records.
  * No numeric constant is implicit: declared tiles and defaults are named.

[Timeouts & Locks]
  Bounded in-memory projections; one small source-summary cache is capped.

[Side-Effect Policy]
  Reads declared source side files only through the cached summary; returns
  new immutable records and never mutates the caller's runtime or model.

"""
from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import InitVar, dataclass, replace
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    NotRequired,
    Protocol,
    TypeAlias,
    TypedDict,
    Unpack,
)

from mindie_agent.core.memo_scope import ScopedMemo
from mindie_agent.sim.ir.total_values import JsonValue, NullToken
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.stack import StackTrackSpec

if TYPE_CHECKING:
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.hardware import Hardware
    from mindie_agent.sim.schema.model import ModelSpec
    from mindie_agent.sim.schema.model_types import QuantSpec


_FeatureValue: TypeAlias = (
    JsonValue | StackTrackSpec | None | Sequence["_FeatureValue"] | Mapping[str, "_FeatureValue"]
)
_FeatureFields: TypeAlias = tuple[tuple[str, _FeatureValue], ...]


_DEFAULT_MT = 128
_DEFAULT_KV_TILE = 128
_DEFAULT_MC2_CHUNKS = 4
_SUMMARY_CACHE_LIMIT = 32
_DEFAULT_MOE_ROWS = 128
_DEFAULT_SPLIT_TARGET = 4096
_DEFAULT_MAX_SPLITS = 8


def _multistream_flags(runtime: Software | None) -> dict[str, bool]:
    fields = _source_fields(runtime.metadata if runtime is not None else ())
    return {
        flag: fields.get(flag) is True
        for flag in ("multistream_kda_proj", "multistream_attention_indexer", "multistream_window_compressed")
    }


def _declared_kda_use_beta_sigmoid(runtime: Software | None) -> int | None:
    """Return the declared KDA option, or None when the case does not set it.

    Native ``recurrent.linear`` removes the separate ``linear_beta_sigmoid``
    producer only when this option is true on a decode source bind. The
    frontend reads the same declaration from feature metadata.
    """
    kernels = runtime.kernels if runtime is not None else None
    if not isinstance(kernels, Mapping):
        return None
    lowerings = kernels.get("lowerings")
    if not isinstance(lowerings, Mapping):
        return None
    binding = lowerings.get("kda")
    if not isinstance(binding, Mapping):
        return None
    options = binding.get("options")
    if not isinstance(options, Mapping) or "use_beta_sigmoid" not in options:
        return None
    value = options["use_beta_sigmoid"]
    if isinstance(value, bool) or (isinstance(value, int) and value in (0, 1)):
        return int(value)
    raise ModelingError("kda_use_beta_sigmoid_invalid")


def _pool_indexer_lowering(runtime: Software | None) -> str:
    """Implementation name of the pool-key lowering, or an empty string."""
    kernels: Mapping[str, JsonValue] = (runtime.kernels if runtime is not None else None) or {}
    if not _is_kernel_dict(kernels):
        return ""
    lowerings = kernels.get("lowerings") or {}
    if not isinstance(lowerings, dict):
        return ""
    binding = lowerings.get("pool_key_indexer")
    if isinstance(binding, str):
        return binding
    if isinstance(binding, dict):
        return str(binding.get("implementation") or "")
    return ""


def _identity_metadata(machine: Hardware | None, model: ModelSpec | None) -> dict[str, _FeatureValue]:
    """Actual deployment identity for compiled feature records.

    This is derived from the unaltered case machine/model, never from a
    measured supply record or a model/case label.  The keys are metadata only;
    a consumer that has no source-backed use for them must leave selection
    unchanged.
    """
    if machine is None:
        return {}
    key = str(machine.hardware_key or
              machine.sku or machine.name or "")
    sku = str(machine.sku or "")
    name = str(machine.name or "")
    arch = str(machine.arch_family or "")
    device = sku or key or name
    model_meta = _source_fields(model.metadata) if model is not None else {}
    model_name = str(model.name or "") if model is not None else ""
    model_id = str(model_meta.get("catalog_key") or
                   model_meta.get("model_catalog_key") or model_name or "")
    result: dict[str, _FeatureValue] = {}
    for field, value in (("hardware_key", key), ("hardware_sku", sku),
                         ("hardware_name", name), ("arch_family", arch),
                         ("device", device), ("model_identifier", model_id)):
        if value:
            result[field] = value
    return result


def _effective_graph_buckets(runtime: Software) -> tuple[int, ...]:
    """Capture sizes selected by the same declared mode as GraphPolicy.

    Full, uniform decode may use full-capture keys; piecewise/eager modes use
    their own keys.  The feature record is not a capture policy fork: only the
    declared runtime fields choose, with the historical graph_buckets fallback
    retained when a legacy case has no explicit capture key list.
    """
    if runtime.effective_capture_scope("decode") == "none" and runtime.effective_capture_scope("prefill") == "none":
        return ()
    capture_mode = str(runtime.graph_capture_mode or "").lower()
    keys = runtime.graph_capture_keys or ()
    piecewise = runtime.piecewise_capture_keys or ()
    buckets = runtime.graph_buckets or ()
    if capture_mode == "full" and not runtime.invalid_full_modes:
        return tuple(int(value) for value in (keys or buckets))
    if capture_mode == "piecewise" or capture_mode == "mixed":
        return tuple(int(value) for value in piecewise)
    return tuple(int(value) for value in buckets)


def _source_items(value: _FeatureValue) -> Iterable[_FeatureValue]:
    if isinstance(value, (str, list, tuple, Mapping)):
        return value
    raise TypeError(f"'{type(value).__name__}' object is not iterable")


def _mrope_section(value: _FeatureValue) -> tuple[int, ...]:
    result = []
    for item in _source_items(value):
        if not isinstance(item, (int, float, str)):
            raise TypeError("mrope_section items must be numeric")
        result.append(int(item))
    return tuple(result)


def _numeric_offset(value: _FeatureValue) -> float:
    if isinstance(value, (int, float, str)):
        return float(value)
    raise TypeError(f"float() argument must be a string or a real number, not '{type(value).__name__}'")


def _model_source_metadata(model: ModelSpec | None) -> dict[str, _FeatureValue]:
    """Promote only explicitly parsed HF source facts into feature metadata.

    No defaults, width guesses or boolean aliases.  The nested
    ``unconsumed_config_fields`` record is the parsed-source carrier for the
    native config; top-level model metadata is accepted only when the parser
    already put the exact key there.
    """
    if model is None:
        return {}
    model_meta = _source_fields(model.metadata)
    unconsumed = model_meta.get("unconsumed_config_fields")
    sources: list[Mapping[str, _FeatureValue]] = [model_meta]
    if isinstance(unconsumed, Mapping):
        sources.append(unconsumed)
    fields: dict[str, _FeatureValue] = {}
    for source in sources:
        rope = source.get("rope_parameters")
        if isinstance(rope, Mapping):
            rope_copy: dict[str, _FeatureValue] = dict(rope)
            if rope_copy.get("mrope_section") is not None:
                try:
                    rope_copy["mrope_section"] = _mrope_section(rope_copy["mrope_section"])
                except (TypeError, ValueError) as exc:
                    raise ModelingError("feature_rope_parameters_mrope_section_invalid") from exc
            fields["rope_parameters"] = rope_copy
        for key in ("mrope_section", "mrope_interleaved",
                    "partial_rotary_factor", "rope_theta", "rope_type"):
            value = source.get(key, rope.get(key) if isinstance(rope, Mapping) else None)
            if value is not None:
                if key == "mrope_section":
                    try:
                        fields[key] = _mrope_section(value)
                    except (TypeError, ValueError) as exc:
                        raise ModelingError("feature_mrope_section_invalid") from exc
                else:
                    fields[key] = value
        value = source.get("routed_scaling_factor")
        if (isinstance(value, (int, float)) and not isinstance(value, bool)
                and math.isfinite(float(value)) and float(value) > 0):
            fields["routed_scaling_factor"] = float(value)
        source_block = source.get("glm51_source")
        if isinstance(source_block, Mapping):
            fields["glm51_source"] = dict(source_block)
    eps = model.norm_eps
    if isinstance(eps, (int, float)) and not isinstance(eps, bool) and eps > 0:
        fields["norm_eps"] = float(eps)
    return fields


def _is_kernel_dict(value: Mapping[str, JsonValue]) -> bool:
    return isinstance(value, dict)


def _feature_cp_plan(value: str) -> str:
    return str(value or "none")


def _source_fields(
    declared: Iterable[tuple[str, _FeatureValue]] | Mapping[str, _FeatureValue],
) -> dict[str, _FeatureValue]:
    return dict(declared or ())


_DeclarationValue: TypeAlias = (
    "NullToken | bool | int | float | str | StackTrackSpec | None | tuple[_DeclarationValue, ...] | _DeclarationList | _DeclarationObject"
)


@dataclass(frozen=True, slots=True)
class _FeatureDeclaration:
    name: str
    value: _DeclarationValue


@dataclass(frozen=True, slots=True)
class _DeclarationList:
    values: tuple[_DeclarationValue, ...]


@dataclass(frozen=True, slots=True)
class _DeclarationObject:
    fields: tuple[_FeatureDeclaration, ...]


def _freeze_feature_value(value: _FeatureValue) -> _DeclarationValue:
    match value:
        case Mapping():
            return _DeclarationObject(tuple(_FeatureDeclaration(key, _freeze_feature_value(item))
                                            for key, item in value.items()))
        case list():
            return _DeclarationList(tuple(map(_freeze_feature_value, value)))
        case None | NullToken() | bool() | int() | float() | str() | StackTrackSpec():
            return value
        case _:
            return tuple(map(_freeze_feature_value, value))


def _feature_value(value: _DeclarationValue) -> _FeatureValue:
    match value:
        case _DeclarationObject(fields):
            return {field.name: _feature_value(field.value) for field in fields}
        case _DeclarationList(values):
            return list(map(_feature_value, values))
        case tuple():
            return tuple(map(_feature_value, value))
        case _:
            return value


def _freeze_feature_fields(
    supplied: _FeatureFields | Mapping[str, _FeatureValue],
) -> tuple[_FeatureDeclaration, ...]:
    fields = sorted(supplied.items()) if isinstance(supplied, Mapping) else supplied
    return tuple(_FeatureDeclaration(name, _freeze_feature_value(value)) for name, value in fields)


_NORMAL_SUMMARY_CACHE: ScopedMemo[tuple[str, int, int, str, int, int], dict[str, _FeatureValue]] = ScopedMemo()


def _source_stat(path: Path) -> tuple[int, int] | None:
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return (stat.st_mtime_ns, stat.st_size)


def _stream_checkpoint_quant_keys(path: Path) -> list[str]:
    """Stream top-level keys of a ModelSlim quant descriptor with bounded memory."""
    from mindie_agent.sim.catalog.checkpoint_reader import iter_json_object_items

    items, _ = iter_json_object_items(path)
    return [str(k) for k, _ in items]


def _stream_checkpoint_weight_map_keys(path: Path) -> set[str]:
    """Stream ``weight_map`` keys from a safetensors index file with bounded memory."""
    from mindie_agent.sim.catalog.checkpoint_reader import iter_json_object_items

    items, _ = iter_json_object_items(path)
    for key, value in items:
        if key == "weight_map" and isinstance(value, Mapping):
            return {str(k) for k in value}
    return set()


def _normal_summary(source_path: Path) -> dict[str, _FeatureValue]:
    """Parse one real source once and cache only its normalized small summary."""
    normal_summaries = _NORMAL_SUMMARY_CACHE.table()
    quant_path = source_path.parent / "quant_model_description.json"
    index_path = source_path.parent / "quant_model_weights.safetensors.index.json"
    qstat = _source_stat(quant_path)
    istat = _source_stat(index_path)
    key = (str(quant_path), *(qstat or (-1, -1)), str(index_path),
           *(istat or (-1, -1)))
    cached = normal_summaries.get(key)
    if cached is not None:
        return cached
    quant_keys: list[str] | None = None
    weight_map_keys: set[str] = set()
    q_status = "ok"
    idx_status = "ok"
    if qstat is None:
        q_status = "unavailable"
    else:
        quant_keys = _stream_checkpoint_quant_keys(quant_path)
    if istat is None:
        idx_status = "unavailable"
    else:
        weight_map_keys = _stream_checkpoint_weight_map_keys(index_path)
    summary: dict[str, _FeatureValue] = {
        "quant_source_status": q_status,
        "weight_index_status": idx_status,
        "quant_manifest_name": quant_path.name if qstat is not None else None,
        "weight_index_name": index_path.name if istat is not None else None,
        "quant_key_count": None,
        "weight_key_count": None,
        "weight_index_complete": False,
        "constructor_wants_bias": None,
        "role_bias": {},
        "trained_layernorm_bias": False,
    }
    if q_status == "ok" and quant_keys is not None:
        summary["quant_key_count"] = len(quant_keys)
        summary["constructor_wants_bias"] = any(
            "norm.bias" in qkey for qkey in quant_keys)
        layers: list[int] = []
        for qkey in quant_keys:
            match = re.match(r"model\.layers\.(\d+)\.", qkey)
            if match:
                layers.append(int(match.group(1)))
        layers = sorted(set(layers))
        summary["weight_key_count"] = len(weight_map_keys)
        index_complete = bool(weight_map_keys) and bool(layers) and all(
            f"model.layers.{layer}.input_layernorm.weight" in weight_map_keys
            and f"model.layers.{layer}.post_attention_layernorm.weight" in weight_map_keys
            for layer in layers) and "model.norm.weight" in weight_map_keys
        summary["weight_index_complete"] = index_complete
        roles: dict[str, dict[str, _FeatureValue]] = {}
        specs = {
            "input_layernorm": [f"model.layers.{layer}.input_layernorm.bias"
                                for layer in layers],
            "post_attention_layernorm": [
                f"model.layers.{layer}.post_attention_layernorm.bias"
                for layer in layers],
            "final_norm": ["model.norm.bias"],
            "indexer_k_norm": [
                f"model.layers.{layer}.self_attn.indexer.k_norm.bias"
                for layer in layers],
        }
        for role_name, expected in specs.items():
            loaded = [ekey for ekey in expected if ekey in weight_map_keys]
            if index_complete:
                absent = [ekey for ekey in expected if ekey not in weight_map_keys]
                unobserved: list[str] = []
            else:
                absent = []
                unobserved = [ekey for ekey in expected if ekey not in weight_map_keys]
            if loaded:
                state = "loaded"
            elif index_complete:
                state = "absent"
            else:
                state = "unobserved"
            roles[role_name] = {
                "state": state,
                "loaded": loaded,
                "absent": absent,
                "unobserved": unobserved,
            }
        summary["role_bias"] = roles
        summary["trained_layernorm_bias"] = any(
            roles.get(name, {}).get("state") == "loaded"
            for name in ("input_layernorm", "post_attention_layernorm"))
    if len(normal_summaries) >= _SUMMARY_CACHE_LIMIT:
        normal_summaries.clear()
    normal_summaries[key] = summary
    return summary


class _NormalSourceFields(TypedDict):
    normal_source: NotRequired[dict[str, _FeatureValue]]


def _normal_source_metadata(
    model: ModelSpec | None, runtime: Software | None = None,
) -> _NormalSourceFields:
    """Normalize declared normalization semantics without synthesizing identity."""
    if model is None:
        return {}
    fields = _source_fields(model.metadata)
    if runtime is not None:
        fields = {**_source_fields(runtime.metadata), **fields}
    raw_source = fields.get("glm51_source")
    source = dict(raw_source) if isinstance(raw_source, Mapping) else {}
    model_type = str(fields.get("source_model_type") or "")
    facts = dict(model.catalog_facts or ())
    raw_norm = facts.get("normalization")
    norm_facts = raw_norm if isinstance(raw_norm, Mapping) else {}
    has_unit_offset = (
        any(bool(p.norm_unit_offset) for p in model.layer_plans)
        or _numeric_offset(norm_facts.get("norm_weight_offset") or 0.0) == 1.0
    )
    resolved: tuple[str | None, float | None, str | None]
    if has_unit_offset:
        resolved = ("AscendGemmaRMSNorm", 1.0, "input_layernorm.initial")
    elif norm_facts:
        resolved = ("AscendRMSNorm", 0.0, "fused_residual")
    else:
        resolved = (None, None, None)
    explicit_class = str(fields.get("rms_norm_source_class") or "") or None
    explicit_offset = fields.get("rms_norm_source_weight_offset")
    explicit_role = str(fields.get("rms_norm_source_role") or "") or None
    source_class = explicit_class or resolved[0]
    offset = explicit_offset if explicit_offset is not None else resolved[1]
    role = explicit_role or resolved[2]
    conflict = bool(explicit_class and resolved[0] and explicit_class != resolved[0])
    normal: dict[str, _FeatureValue] = {
        "source_model_type": model_type or None,
        "source_class": source_class,
        "source_weight_offset": offset,
        "source_role": role,
        "source_conflict": conflict,
        "package": {},
        "quant_manifest_sha256": str(source.get("quant_manifest_sha256") or "") or None,
    }
    for key in ("stack_source_revision", "stack_package",
                "layernorm_source_sha256", "device_op_source_sha256",
                "engine_source_revision"):
        if fields.get(key):
            normal[key] = str(fields[key])
    if explicit_class:
        normal["explicit_source_class"] = explicit_class
    if explicit_offset is not None:
        normal["explicit_source_weight_offset"] = explicit_offset
    if explicit_role:
        normal["explicit_source_role"] = explicit_role
    # Only a nonempty declared semantic source path; never Path('')/cwd.
    raw_source_path = str(source.get("model_config") or "")
    source_path = Path(raw_source_path) if raw_source_path else None
    if source_path is None:
        fallback = str(fields.get("source_model_path") or "")
        if fallback and Path(fallback).is_dir():
            source_path = Path(fallback) / "config.json"
    if source_path is None or not source_path.is_file():
        normal["quant_source_status"] = (
            "no_declared_semantic_source" if source_path is None
            else "semantic_source_path_unavailable")
        normal["weight_index_status"] = normal["quant_source_status"]
        normal["constructor_wants_bias"] = None
        normal["role_bias"] = {}
        return {"normal_source": normal}
    normal.update(_normal_summary(source_path))
    return {"normal_source": normal}


def _runtime_metadata(runtime: Software | None, machine: Hardware | None = None, model: ModelSpec | None = None) -> _FeatureFields:
    fields = _source_fields(runtime.metadata if runtime is not None else ())
    if runtime is not None and runtime.dspark.present:
        # A directly supplied block-drafter specification is the declared
        # speculative width; an explicit metadata entry keeps precedence.
        fields.setdefault("draft_proposal_tokens", runtime.dspark.value.draft_len)
    fields.update(_identity_metadata(machine, model))
    fields.update(_model_source_metadata(model))
    normal = _normal_source_metadata(model, runtime).get("normal_source")
    if normal:
        _ns = dict(normal)
        fields["normal_source"] = _ns
        if _ns.get("source_model_type"):
            fields["source_model_type"] = _ns["source_model_type"]
        if _ns.get("source_class"):
            fields["rms_norm_source_class"] = _ns["source_class"]
        if _ns.get("source_weight_offset") is not None:
            fields["rms_norm_source_weight_offset"] = _ns["source_weight_offset"]
        if _ns.get("source_role"):
            fields["rms_norm_source_role"] = _ns["source_role"]
        package = _ns.get("package")
        if isinstance(package, Mapping):
            for key, value in package.items():
                fields.setdefault(key, value)
        native_norm = _ns.get("native_norm")
        if isinstance(native_norm, Mapping) and native_norm:
            fields["native_norm"] = dict(native_norm)
    declared = _declared_kda_use_beta_sigmoid(runtime)
    if declared is not None:
        fields["kda_use_beta_sigmoid"] = declared
    # The analytical producer and the CANN KeyPool caller are different
    # contracts. Record only the CANN selection so a missing lowering stays
    # on the analytical default.
    if _pool_indexer_lowering(runtime) == "ascend_cann_keypool_caller":
        fields["pool_key_indexer"] = "ascend_cann_keypool_caller"
    # Deployment block size.  Attention uses it only for incremental q=1
    # page-table index traffic.  A missing or zero value stays off that path.
    block = (runtime.kv_block_size if runtime is not None else 0) or 0
    if isinstance(block, bool) or not isinstance(block, int) or block < 0:
        raise ModelingError("kv_block_size_invalid")
    if block > 0:
        fields["kv_block_size"] = block
    if "cp_kv_cache_interleave_size" not in fields and block > 0:
        fields["cp_kv_cache_interleave_size"] = block
    max_model_len = (runtime.max_model_len if runtime is not None else 0) or 0
    if isinstance(max_model_len, bool) or not isinstance(max_model_len, int) or max_model_len < 0:
        raise ModelingError("max_model_len_invalid")
    if max_model_len > 0:
        fields["max_model_len"] = max_model_len
    # Source MC2 capacity reads the configured scheduler budgets directly.
    # These are runtime declarations, not timing inputs; a missing value keeps
    # the historical static recipe and the selector's own branch.
    budgets = (("max_num_batched_tokens", runtime.max_num_batched_tokens),
               ("max_num_seqs", runtime.max_num_seqs)) if runtime is not None else ()
    for key, budget in budgets:
        value = budget or 0
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ModelingError(f"runtime_{key}_invalid")
        if value > 0:
            fields[key] = value
    kernels = runtime.kernels if runtime is not None else None
    if isinstance(kernels, Mapping) and "sequence_parallel" in kernels:
        decl = kernels.get("sequence_parallel")
        if not isinstance(decl, Mapping):
            raise ModelingError("runtime_sequence_parallel_invalid")
        fields["sequence_parallel"] = dict(decl)
    if isinstance(kernels, Mapping) and "lowerings" in kernels:
        lowerings = kernels.get("lowerings") or {}
        if not isinstance(lowerings, Mapping):
            raise ModelingError("runtime_lowerings_invalid")
        fields["source_lowerings"] = tuple(sorted(str(key) for key in lowerings))
        fusion = lowerings.get("native_fusion")
        if isinstance(fusion, Mapping):
            options = fusion.get("options")
            if isinstance(options, Mapping):
                roles = options.get("roles")
                if roles:
                    fields["native_fusion_roles"] = tuple(
                        str(role) for role in _source_items(roles))
                profiles = options.get("program_profiles")
                if isinstance(profiles, Mapping):
                    fields["native_fusion_profiles"] = tuple(sorted(
                        (str(key), str(value)) for key, value in profiles.items()))
    return tuple(sorted(fields.items()))


def _machine_aic_cores(machine: Hardware | None) -> int | None:
    """Declared AIC count; structure-only callers retain an unresolved value."""
    dies = machine.dies if machine is not None else ()
    if dies and dies[0].aic_count:
        return int(dies[0].aic_count)
    return None


class _FeatureOverrides(TypedDict, total=False):
    tp: int
    ep: int
    etp: int
    pp: int
    dp: int
    cp: int
    pcp: int
    cp_plan: str
    activation_dtype: str
    quant_activation_format: str
    weight_dtype: str
    kv_dtype: str
    index_dtype: str
    quant: QuantSpec | None
    graph_buckets: tuple[int, ...]
    multistream_shared_expert: bool
    multistream_kda_proj: bool
    multistream_attention_indexer: bool
    multistream_window_compressed: bool
    moe_recipe: str
    mc2_chunks: int
    lowering_passes: tuple[str, ...]
    final_norm_scope: str
    token_tile: int
    kv_tile: int
    cores: int | None
    moe_row_tile: int
    split_target: int
    max_splits: int
    metadata: _FeatureFields | Mapping[str, _FeatureValue]


@dataclass(frozen=True, slots=True)
class _FeatureConfigFields:
    tp: int = 1
    ep: int = 1
    etp: int = 1
    pp: int = 1
    dp: int = 1
    cp: int = 1
    pcp: int = 1
    cp_plan: str = "none"
    activation_dtype: str = "bf16"
    quant_activation_format: str = ""
    weight_dtype: str = "bf16"
    kv_dtype: str = "bf16"
    index_dtype: str = "int8"
    quant: QuantSpec | None = None
    graph_buckets: tuple[int, ...] = ()
    multistream_shared_expert: bool = False
    multistream_kda_proj: bool = False
    multistream_attention_indexer: bool = False
    multistream_window_compressed: bool = False
    moe_recipe: str = "alltoall"
    mc2_chunks: int = _DEFAULT_MC2_CHUNKS
    lowering_passes: tuple[str, ...] = ("activation_quantization",)
    final_norm_scope: str = "all"
    token_tile: int = _DEFAULT_MT
    kv_tile: int = _DEFAULT_KV_TILE
    cores: int | None = None
    moe_row_tile: int = _DEFAULT_MOE_ROWS
    split_target: int = _DEFAULT_SPLIT_TARGET
    max_splits: int = _DEFAULT_MAX_SPLITS
    declaration_fields: tuple[_FeatureDeclaration, ...] = ()


@dataclass(frozen=True, slots=True)
class _FeatureConfigInput(_FeatureConfigFields):
    metadata: InitVar[_FeatureFields | Mapping[str, _FeatureValue] | None] = None

    def __post_init__(self, metadata: _FeatureFields | Mapping[str, _FeatureValue] | None) -> None:
        for name, value in (("tp", self.tp), ("ep", self.ep), ("etp", self.etp),
                            ("pp", self.pp), ("dp", self.dp), ("cp", self.cp), ("pcp", self.pcp)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ModelingError(f"feature_parallel_invalid:{name}")
        tiles = (("token_tile", self.token_tile), ("kv_tile", self.kv_tile),
                 ("moe_row_tile", self.moe_row_tile), ("split_target", self.split_target),
                 ("max_splits", self.max_splits))
        core_tile = (("cores", self.cores),) if self.cores is not None else ()
        for name, value in tiles + core_tile:
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ModelingError(f"feature_tile_invalid:{name}")
        for dtype in (self.activation_dtype, self.weight_dtype, self.kv_dtype, self.index_dtype):
            dtype_bytes(dtype)
        if self.quant_activation_format:
            dtype_bytes(self.quant_activation_format)
        if self.final_norm_scope not in {"all", "selected"}:
            raise ModelingError("feature_final_norm_scope_invalid")
        if self.cp_plan not in {"none", "dcp", "dsa_cp", "pcp", "pcp_dcp"}:
            raise ModelingError(f"feature_cp_plan_invalid:{self.cp_plan}")
        if self.moe_recipe not in {"allgather", "alltoall", "mc2", "tp_join_reduce",
                                   "local_expert_reduce"}:
            raise ModelingError(f"feature_moe_recipe_invalid:{self.moe_recipe}")
        if self.mc2_chunks < 1:
            raise ModelingError("feature_mc2_chunks_invalid")
        declarations = self.declaration_fields if metadata is None else _freeze_feature_fields(metadata)
        _FeatureConfigFields.__init__(
            self, tp=self.tp, ep=self.ep, etp=self.etp, pp=self.pp, dp=self.dp, cp=self.cp, pcp=self.pcp,
            cp_plan=self.cp_plan, activation_dtype=self.activation_dtype,
            quant_activation_format=self.quant_activation_format, weight_dtype=self.weight_dtype,
            kv_dtype=self.kv_dtype, index_dtype=self.index_dtype, quant=self.quant,
            graph_buckets=tuple(sorted(set(self.graph_buckets))),
            multistream_shared_expert=self.multistream_shared_expert, multistream_kda_proj=self.multistream_kda_proj,
            multistream_attention_indexer=self.multistream_attention_indexer,
            multistream_window_compressed=self.multistream_window_compressed, moe_recipe=self.moe_recipe,
            mc2_chunks=self.mc2_chunks, lowering_passes=tuple(self.lowering_passes),
            final_norm_scope=self.final_norm_scope, token_tile=self.token_tile, kv_tile=self.kv_tile,
            cores=self.cores, moe_row_tile=self.moe_row_tile, split_target=self.split_target,
            max_splits=self.max_splits, declaration_fields=declarations,
        )

class FeatureConfig(_FeatureConfigInput):
    """Normalized runtime and model declarations with implementation tiles."""

    __slots__ = ()

    @property
    def metadata(self) -> _FeatureFields:
        return self.declarations

    @property
    def declarations(self) -> _FeatureFields:
        """Return the normalized runtime and model declarations in wire order."""
        return tuple((field.name, _feature_value(field.value)) for field in self.declaration_fields)

    @property
    def activation_format(self) -> str:
        declared = self.quant_activation_format or self.activation_dtype
        if not declared:
            raise ModelingError("feature_activation_dtype_required")
        return declared

    @property
    def world_size(self) -> int:
        return self.dp * self.pp * self.tp * self.pcp

    @property
    def etp_width(self) -> int: return max(1, self.etp)

    @property
    def max_bucket(self) -> int: return max(self.graph_buckets) if self.graph_buckets else 0

    def project(self, *, tp: int = 0, dp: int = 0, ep: int = 0, pp: int = 0,
                cores: int | None = None, graph_buckets: Iterable[int] | None = None,
                kv_dtype: str = "", kv_bf16_override: bool = False) -> FeatureConfig:
        tp_v, dp_v = max(1, tp or self.tp), max(1, dp or self.dp)
        ep_v = max(1, int(ep or self.ep))
        # ETP is the remaining TP shard of each expert, not DP*TP/EP.  EP
        # groups already live in the DP*TP domain; EP beyond TP leaves ETP=1.
        etp_v = (tp_v if ep_v <= 1 else
                 (tp_v // ep_v if ep_v <= tp_v and tp_v % ep_v == 0 else 1))
        fields = dict(self.declarations)
        if kv_bf16_override:
            fields["kv_bf16_override"] = 1
        updates: _FeatureOverrides = dict(tp=tp_v, dp=dp_v, ep=ep_v, etp=etp_v,
                                       pp=max(1, pp or self.pp),
                                       graph_buckets=(tuple(self.graph_buckets)
                                                      if graph_buckets is None or not tuple(graph_buckets)
                                                      else tuple(graph_buckets)),
                                       metadata=tuple(sorted(fields.items())))
        if cores is not None and cores > 0:
            updates["cores"] = int(cores)
        if kv_dtype:
            updates["kv_dtype"] = kv_dtype
        return replace(self, **updates)

    @classmethod
    def from_runtime(cls, runtime: Software, model: ModelSpec | None = None,
                     *, machine: Hardware | None = None) -> FeatureConfig:
        parallel = runtime.parallel if runtime is not None else ParallelSpec()
        if not isinstance(parallel, ParallelSpec):
            raise ModelingError("feature_parallel_record_invalid")
        quant = model.quant.value if model is not None and model.quant.present else None
        stream_flags = _multistream_flags(runtime)
        declared_etp = int(parallel.etp or 0)
        if declared_etp < 1:
            declared_etp = (parallel.tp if parallel.ep <= 1 else
                            (parallel.tp // parallel.ep
                             if parallel.ep <= parallel.tp and parallel.tp % parallel.ep == 0
                             else 1))
        fields: _FeatureOverrides = dict(
            tp=parallel.tp, ep=parallel.ep, etp=declared_etp,
            pp=parallel.pp, dp=parallel.dp, cp=parallel.cp, pcp=parallel.pcp,
            cp_plan=_feature_cp_plan(parallel.cp_plan),
            activation_dtype=model.activation_dtype if model else "bf16",
            quant_activation_format=(str(quant.activation_format)
                                     if quant is not None and quant.activation_format else ""),
            weight_dtype=model.weight_dtype if model else "bf16",
            kv_dtype=((str(quant.kv_dtype or "") if quant else "") or
                      (model.kv_dtype if model else "bf16")),
            quant=quant,
            graph_buckets=_effective_graph_buckets(runtime),
            multistream_shared_expert=bool(runtime.multistream_overlap_shared_expert),
            multistream_kda_proj=stream_flags["multistream_kda_proj"],
            multistream_attention_indexer=stream_flags["multistream_attention_indexer"],
            multistream_window_compressed=stream_flags["multistream_window_compressed"],
            moe_recipe=str(runtime.moe_recipe),
            mc2_chunks=int(runtime.mc2_chunks),
            lowering_passes=tuple(runtime.lowering_passes),
            final_norm_scope=str(runtime.final_norm_scope),
            cores=_machine_aic_cores(machine),
            metadata=_runtime_metadata(runtime, machine, model),
        )
        if quant is not None:
            fields["index_dtype"] = quant.index_dtype
        return cls(**fields)

    @classmethod
    def from_model(cls, model: ModelSpec, *, machine: Hardware | None = None,
                   **overrides: Unpack[_FeatureOverrides]) -> FeatureConfig:
        quant = model.quant.value if model.quant.present else None
        base: _FeatureOverrides = dict(
            activation_dtype=model.activation_dtype,
            quant_activation_format=(str(quant.activation_format)
                                     if quant is not None and quant.activation_format else ""),
            weight_dtype=model.weight_dtype,
            kv_dtype=((quant.kv_dtype if quant else "")
                      or model.kv_dtype),
            quant=quant,
            cp_plan=(("dcp" if int(overrides.get("cp", 1) or 1) > 1 else "none")
                     if "cp_plan" not in overrides else str(overrides["cp_plan"])),
            metadata=tuple(sorted({**_identity_metadata(machine, model),
                                  **_model_source_metadata(model)}.items())),
        )
        if quant is not None:
            base["index_dtype"] = quant.index_dtype
        base.setdefault("cores", _machine_aic_cores(machine))
        if "etp" not in overrides:
            tp = int(overrides.get("tp", 1) or 1)
            ep = int(overrides.get("ep", 1) or 1)
            base["etp"] = ((tp if ep <= 1 else
                            (tp // ep if ep <= tp and tp % ep == 0 else 1))
                           if tp > 0 else 1)
        base.update(overrides)
        for name, dtype in (("activation_dtype", base["activation_dtype"]),
                            ("weight_dtype", base["weight_dtype"]), ("kv_dtype", base["kv_dtype"])):
            if not dtype:
                raise ModelingError(f"feature_dtype_required:{name}")
        return cls(**base)

    def with_parallel(self, parallel: ParallelSpec) -> FeatureConfig:
        eff_etp = min(self.etp, parallel.tp) if parallel.tp > 0 else self.etp
        return replace(self, tp=parallel.tp, ep=parallel.ep, pp=parallel.pp,
                       dp=parallel.dp, cp=parallel.cp, pcp=parallel.pcp,
                       etp=eff_etp,
                       cp_plan=str(parallel.cp_plan))

__all__ = ["FeatureConfig"]

_ENV_MACHINE = 2

_ENV_MODEL = 0

_ENV_FEATURES = 4

_ENV_RUNTIME = 1

FINAL_LAYER = -1

_ENV_REPLICA = 3


SERVICE_FAMILIES = frozenset({"sampling", "acceptance", "token_commit"})
_TRIGGERS = {
    "sampling": "per_invocation",
    "acceptance": "per_invocation_when_proposals",
    "token_commit": "per_request_per_invocation",
}



class _ReplaceAnalyticalFields(Protocol):
    def __call__(self, runtime: Software, /, *, metadata: _FeatureFields) -> Software: ...


_replace_analytical_fields: _ReplaceAnalyticalFields = replace


def _analytical_names(value: _FeatureValue) -> tuple[str, ...]:
    names = []
    for item in _source_items(value):
        if not isinstance(item, str):
            raise TypeError("analytical implementation names must be strings")
        names.append(item)
    return tuple(names)


def mark_analytical_runtime(
    runtime: Software, selections: Iterable[Mapping[str, _FeatureValue]] | None,
) -> Software:
    """Retain policy-resolved analytical decisions on the immutable runtime.

    A policy may remove a selector after choosing its analytical fallback.
    Downstream source-default resolvers must see that decision instead of
    treating the absent binding as permission to install a native source.
    """
    names = {str(record.get("selector"))
             for record in (selections or ())
             if record.get("coverage") == "analytical_semantic_work"}
    names.discard("")
    if not names:
        return runtime
    fields = _source_fields(runtime.metadata)
    previous = _analytical_names(fields.get(ANALYTICAL_SELECTIONS) or ())
    fields[ANALYTICAL_SELECTIONS] = tuple(sorted(set(previous) | names))
    return _replace_analytical_fields(runtime, metadata=tuple(fields.items()))


ANALYTICAL_SELECTIONS = "analytical_implementations"
