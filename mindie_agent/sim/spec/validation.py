# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Closed L0 enum types, scalar/pair validators, and canonical wire encoders.

[Role] Provide strict L0 domain types and deterministic validation/wire helpers
  shared across ``sim/spec/`` without duplicating checking logic.
[Invariants] Strictly L0; distinguishes ``UNSET`` from ``False`` and ``0`` in
  both validation and wire serialization.
[Timeouts & Locks] Pure stdlib arithmetic and checks; no I/O or locks.
[Side-Effect Policy] None.
"""
from __future__ import annotations

import math
import re
from collections.abc import Collection, Mapping, Sequence
from enum import Enum
from types import MappingProxyType
from typing import Final, Literal, TypeVar

from mindie_agent.sim.ir.bindings import ModelingError
from mindie_agent.sim.ir.total_values import JsonNull, JsonObject, JsonValue
from mindie_agent.sim.schema.json_wire import JsonTree, normalize_json, normalize_json_object
from mindie_agent.sim.schema.model_types import (
    MX_SCALE_GROUP_SIZE,
    QuantSpec,
    category_overrides_from_mapping,
    layer_overrides_from_mapping,
)

from .diagnostics import invalid_value_error
from .overrides import UNSET, Maybe, UnsetType

_T = TypeVar("_T")
_V = TypeVar("_V")


class KeepType(Enum):
    """Internal sentinel used by ``SimulationSpec.with_*`` to keep existing field values."""

    KEEP = "KEEP"


KEEP: Final[KeepType] = KeepType.KEEP

AdmissionTier = Literal[
    "certified_shipping",
    "structural_probe",
    "counterfactual_hypothesis",
]
HcclExpansionMode = Literal[
    "AIV",
    "AI_CPU",
    "CCU_SCHED",
    "CCU_MS",
    "SDMA",
    "HOST",
    "HOST_TS",
]
GraphCaptureMode = Literal[
    "eager",
    "piecewise",
    "full",
    "full_decode_only",
    "full_and_piecewise",
]
WorkloadRole = Literal[
    "colocated",
    "unified",
    "prefill",
    "decode",
    "pd_prefill",
    "pd_decode",
    "pd_disaggregated",
    "diffusion",
]
SpeculationMethod = Literal[
    "none",
    "mtp",
    "eagle",
    "eagle3",
    "dflash",
    "dflash2",
    "dspark",
    "ngram",
    "draft_model",
]
SpeculationMethodAlias = Literal[
    "off",
    "deepseek_mtp",
    "qwen3_5_mtp",
    "qwen3_next_mtp",
    "glm_mtp",
    "glm5_mtp",
    "kimi_mtp",
    "ngram_gpu",
    "suffix",
    "medusa",
]
FeatureTrackKind = Literal["eager", "shipping", "proposed", "target"]
MoeRoutingAssumptionKind = Literal["probabilistic", "continuous_balanced", "grouped_balanced"]
MoeCommModeKind = Literal[
    "auto",
    "allgather",
    "alltoall",
    "alltoallv",
    "mc2",
    "dynamic",
    "ep_alltoall",
]
CollectiveStartupMode = Literal["calibrated", "nominal", "zero"]
MatrixComputePolicy = Literal["native", "fallback_bf16", "strict"]
TaskQueueLevelSpec = Literal[0, 1, 2]
ProfilerStepPhase = Literal["", "prefill", "decode"]
ProfilerStepScope = Literal["", "model", "body"]

ADMISSION_TIERS: Final[frozenset[str]] = frozenset({
    "certified_shipping",
    "structural_probe",
    "counterfactual_hypothesis",
})
HCCL_EXPANSION_MODES: Final[frozenset[str]] = frozenset({
    "AIV",
    "AI_CPU",
    "CCU_SCHED",
    "CCU_MS",
    "SDMA",
    "HOST",
    "HOST_TS",
})
GRAPH_CAPTURE_MODES: Final[frozenset[str]] = frozenset({
    "eager",
    "piecewise",
    "full",
    "full_decode_only",
    "full_and_piecewise",
})
WORKLOAD_ROLES: Final[frozenset[str]] = frozenset({
    "colocated",
    "unified",
    "prefill",
    "decode",
    "pd_prefill",
    "pd_decode",
    "pd_disaggregated",
    "diffusion",
})
MOE_ROUTING_ASSUMPTIONS: Final[frozenset[str]] = frozenset({
    "probabilistic",
    "continuous_balanced",
    "grouped_balanced",
})
SPECULATION_METHODS: Final[frozenset[str]] = frozenset({
    "none",
    "mtp",
    "eagle",
    "eagle3",
    "dflash",
    "dflash2",
    "dspark",
    "ngram",
    "draft_model",
})
SPECULATION_METHOD_ALIASES: Final[Mapping[str, SpeculationMethod]] = MappingProxyType({
    "none": "none",
    "off": "none",
    "mtp": "mtp",
    "deepseek_mtp": "mtp",
    "qwen3_5_mtp": "mtp",
    "qwen3_next_mtp": "mtp",
    "glm_mtp": "mtp",
    "glm5_mtp": "mtp",
    "kimi_mtp": "mtp",
    "eagle": "eagle",
    "eagle3": "eagle3",
    "dflash": "dflash",
    "dflash2": "dflash2",
    "dspark": "dspark",
    "ngram": "ngram",
    "ngram_gpu": "ngram",
    "suffix": "ngram",
    "draft_model": "draft_model",
    "medusa": "draft_model",
})
_QUANT_RECIPE_RE: Final[re.Pattern[str]] = re.compile(
    r"^w([1-9][0-9]?)a([1-9][0-9]?)(?:c([1-9][0-9]?))?(?:_(?:dynamic|static|int8|mxfp|mxfp4|mxfp8|pertoken|flatquant_dynamic))?$"
)
_VENDOR_FP8_RECIPE_RE: Final[re.Pattern[str]] = re.compile(r"^[a-z0-9]+_v[0-9]+_fp8$")
_KNOWN_QUANT_TOKENS: Final[frozenset[str]] = frozenset({
    "none", "auto", "ascend", "bf16", "bfloat16", "fp16", "float16", "fp32", "float32",
    "int8", "c8", "int4", "fp8", "fp8_e4m3", "fp8_e4m3fn", "fp8_block", "fp8_dynamic",
    "hf_fp8_block", "hifp8", "hifloat8", "mxfp8", "mxfp4", "mxfp8_mxfp4", "mxfp8+mxfp4",
    "quarot_mxfp8_mxfp4", "mxfp4_all", "mxfp4_routed_only", "mxfp8_w8a8", "mxfp8_dynamic",
    "fp8_dynamic+mxfp4_experts", "w8a8s", "w8a8_dyn", "w8a8_pertoken", "w8a8-mxfp8",
    "w8a8+w8a8_dynamic", "w4a8-int8", "w4a8-mxfp", "w4a8-mxfp4", "mxfp4_w4a8",
    "w8a8_mxfp8+w4a8_mxfp", "w4a4-mxfp4", "compressed_tensors_w4a16", "compressed-tensors",
    "nvfp4", "quarot", "modelslim", "awq", "gptq", "smoothquant", "modelopt_mxfp8",
})
_QUANT_SPEC_ALLOWED_KEYS: Final[frozenset[str]] = frozenset({
    "name", "weight_format", "activation_format", "expert_weight_format", "weight_block",
    "expert_block", "scale_format", "scale_bytes", "kv_dtype", "index_dtype",
    "index_scale_dtype", "exclusions", "float_exclusions", "engram_table_mode", "source",
    "notes", "activation_group_size", "activation_scale_format", "activation_scale_pack",
    "category_overrides", "native_format", "int8_weight_metadata",
    "runtime_weight_scale_format", "runtime_weight_scale_bytes",
    "runtime_activation_scale_format", "runtime_int8_weight_metadata", "output_format",
    "norm_storage", "norm_runtime", "layer_quant_overrides", "weight_symmetric",
    "expert_quant_count", "expert_quant_overrides", "explicit_weight_categories",
})
_DEFAULT_SCALE_BYTES: Final[float] = 4.0
FEATURE_TRACKS: Final[frozenset[str]] = frozenset({"eager", "shipping", "proposed", "target"})
MOE_COMM_MODES: Final[frozenset[str]] = frozenset({
    "auto",
    "allgather",
    "alltoall",
    "alltoallv",
    "mc2",
    "dynamic",
    "ep_alltoall",
})
COLLECTIVE_STARTUP_MODES: Final[frozenset[str]] = frozenset({"calibrated", "nominal", "zero"})
MATRIX_COMPUTE_POLICIES: Final[frozenset[str]] = frozenset({"native", "fallback_bf16", "strict"})
TASK_QUEUE_LEVELS: Final[frozenset[int]] = frozenset({0, 1, 2})
FUSED_MC2_LEVELS: Final[frozenset[int]] = frozenset({0, 1, 2, 3})
PROFILER_PHASES: Final[frozenset[str]] = frozenset({"", "prefill", "decode"})
PROFILER_SCOPES: Final[frozenset[str]] = frozenset({"", "model", "body"})
UNSET_WIRE_MARKER: Final[str] = "__mindie_sim_unset__"


def pick_value(new_val: _T | KeepType, current: _T) -> _T:
    if isinstance(new_val, KeepType):
        return current
    return new_val


def require_pos_int(value: int | UnsetType, path: str) -> None:
    if value is UNSET:
        return
    if type(value) is not int or value < 1:
        raise invalid_value_error(
            path,
            value,
            reason="Expected a positive integer >= 1.",
            suggested_fix=f"Pass an integer >= 1 for {path}.",
        )


def require_nonneg_int(value: int | UnsetType, path: str) -> None:
    if value is UNSET:
        return
    if type(value) is not int or value < 0:
        raise invalid_value_error(
            path,
            value,
            reason="Expected a non-negative integer >= 0.",
            suggested_fix=f"Pass an integer >= 0 for {path}.",
        )


def require_bool(value: bool | UnsetType, path: str) -> None:
    if value is UNSET:
        return
    if type(value) is not bool:
        raise invalid_value_error(
            path,
            value,
            reason="Expected a boolean value (True or False).",
            suggested_fix=f"Pass True or False for {path}.",
        )


def require_pos_float(
    value: float | UnsetType,
    path: str,
    *,
    minimum: float = 0.0,
    strict_gt: bool = True,
) -> None:
    if value is UNSET:
        return
    if type(value) not in (int, float) or not math.isfinite(float(value)):
        raise invalid_value_error(
            path,
            value,
            reason="Expected a finite numeric value.",
            suggested_fix=f"Pass a finite float for {path}.",
        )
    fval = float(value)
    if (strict_gt and fval <= minimum) or (not strict_gt and fval < minimum):
        op = ">" if strict_gt else ">="
        raise invalid_value_error(
            path,
            value,
            reason=f"Expected a value {op} {minimum}.",
            suggested_fix=f"Pass a finite number {op} {minimum} for {path}.",
        )


def require_member(value: str | UnsetType, allowed: Collection[str], path: str) -> None:
    if value is UNSET:
        return
    if value not in allowed:
        choices = ", ".join(sorted(allowed))
        raise invalid_value_error(
            path,
            value,
            reason=f"Unsupported value {value!r}; allowed values: {choices}.",
            suggested_fix=f"Choose one of: {choices}.",
        )


def require_int_member(value: int | UnsetType, allowed: Collection[int], path: str) -> None:
    if value is UNSET:
        return
    if type(value) is not int or value not in allowed:
        choices = ", ".join(str(item) for item in sorted(allowed))
        raise invalid_value_error(
            path,
            value,
            reason=f"Unsupported integer {value!r}; allowed values: {choices}.",
            suggested_fix=f"Choose one of: {choices}.",
        )


def require_nonempty_str(value: str | UnsetType, path: str) -> None:
    if value is UNSET:
        return
    if not isinstance(value, str) or not value.strip():
        raise invalid_value_error(
            path,
            value,
            reason="Expected a non-empty string.",
            suggested_fix=f"Provide a non-empty string for {path}.",
        )


def require_pos_int_pairs(value: tuple[tuple[str, int], ...] | UnsetType, path: str) -> None:
    if value is UNSET:
        return
    if not isinstance(value, tuple):
        raise invalid_value_error(
            path,
            value,
            reason="Expected a tuple of (key, positive int) pairs.",
            suggested_fix=f"Provide unique (key, int >= 1) pairs for {path}.",
        )
    seen: set[str] = set()
    for entry in value:
        if not isinstance(entry, tuple) or len(entry) != 2:
            raise invalid_value_error(
                path,
                entry,
                reason="Entries must be (key, positive int) pairs.",
                suggested_fix=f"Provide unique (key, int >= 1) pairs for {path}.",
            )
        key, width = entry
        if not isinstance(key, str) or not key.strip() or type(width) is not int or width < 1 or key in seen:
            raise invalid_value_error(
                path,
                (key, width),
                reason="Entries must have unique non-empty keys and integer widths >= 1.",
                suggested_fix=f"Provide unique (key, int >= 1) pairs for {path}.",
            )
        seen.add(key)


def require_pos_int_tuple(
    value: tuple[int, ...] | UnsetType,
    path: str,
    *,
    allow_empty: bool = False,
) -> None:
    if value is UNSET:
        return
    if not isinstance(value, tuple) or (not allow_empty and not value) or any(type(n) is not int or n < 1 for n in value):
        qualifier = "tuple" if allow_empty else "non-empty tuple"
        raise invalid_value_error(
            path,
            value,
            reason=f"{path} must be a {qualifier} of positive integers.",
            suggested_fix=f"Provide positive integers for {path}, e.g. (1, 4, 16).",
        )


def normalize_speculation_method(value: str, path: str = "speculation.method") -> tuple[SpeculationMethod, bool]:
    """Normalize canonical or vLLM-Ascend aliased speculative methods."""
    token = value.strip().lower()
    matched = SPECULATION_METHOD_ALIASES.get(token)
    if matched is None:
        choices = ", ".join(sorted(SPECULATION_METHODS))
        raise invalid_value_error(
            path,
            value,
            reason=f"Unsupported value {value!r}; allowed values: {choices}.",
            suggested_fix=f"Choose one of: {choices}.",
        )
    return matched, token != matched


def require_valid_quant_token(value: str | UnsetType, path: str) -> None:
    """Reject unknown quantization override strings with canonical invalid_quant_override token."""
    if value is UNSET:
        return
    token = value.strip().lower()
    if (
        token in _KNOWN_QUANT_TOKENS
        or _QUANT_RECIPE_RE.fullmatch(token) is not None
        or _VENDOR_FP8_RECIPE_RE.fullmatch(token) is not None
    ):
        return
    raise invalid_value_error(
        path,
        value,
        reason=f"invalid_quant_override:{value} (unrecognized quantization recipe).",
        suggested_fix="Pass a supported quantization preset (e.g. bf16, w8a8_dynamic, w4a8_dynamic, w8a8_mxfp8, fp8) or a structured QuantSpec.",
    )


def _q_str(raw: JsonObject, key: str, default: str, path: str) -> str:
    if key not in raw or raw[key] is JsonNull.NULL:
        return default
    val = raw[key]
    if not isinstance(val, str):
        raise invalid_value_error(f"{path}.{key}", val, reason="Expected string.", suggested_fix=f"Pass a string for {path}.{key}.")
    return val


def _q_int(raw: JsonObject, key: str, default: int, path: str) -> int:
    if key not in raw or raw[key] is JsonNull.NULL:
        return default
    val = raw[key]
    if type(val) is not int:
        raise invalid_value_error(f"{path}.{key}", val, reason="Expected strict integer.", suggested_fix=f"Pass an integer for {path}.{key}.")
    return val


def _q_float(raw: JsonObject, key: str, default: float, path: str) -> float:
    if key not in raw or raw[key] is JsonNull.NULL:
        return default
    val = raw[key]
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
        return float(val)
    raise invalid_value_error(f"{path}.{key}", val, reason="Expected finite number.", suggested_fix=f"Pass a finite float for {path}.{key}.")


def _q_bool(raw: JsonObject, key: str, default: bool, path: str) -> bool:
    if key not in raw or raw[key] is JsonNull.NULL:
        return default
    val = raw[key]
    if type(val) is not bool:
        raise invalid_value_error(f"{path}.{key}", val, reason="Expected strict boolean.", suggested_fix=f"Pass True or False for {path}.{key}.")
    return val


def _q_str_tuple(raw: JsonObject, key: str, path: str) -> tuple[str, ...]:
    if key not in raw or raw[key] is JsonNull.NULL:
        return ()
    val = raw[key]
    if not isinstance(val, list):
        raise invalid_value_error(f"{path}.{key}", val, reason="Expected list of strings.", suggested_fix=f"Pass string items for {path}.{key}.")
    out: list[str] = []
    for item in val:
        if not isinstance(item, str):
            raise invalid_value_error(f"{path}.{key}", item, reason="Expected list of strings.", suggested_fix=f"Pass string items for {path}.{key}.")
        out.append(item)
    return tuple(out)


def _q_str_pairs(raw: JsonObject, key: str, path: str) -> tuple[tuple[str, str], ...]:
    if key not in raw or raw[key] is JsonNull.NULL:
        return ()
    val = raw[key]
    if isinstance(val, dict):
        return tuple(sorted((str(k), str(v)) for k, v in val.items()))
    if isinstance(val, list):
        out: list[tuple[str, str]] = []
        for item in val:
            if not isinstance(item, list) or len(item) != 2 or not isinstance(item[0], str) or not isinstance(item[1], str):
                raise invalid_value_error(f"{path}.{key}", item, reason="Expected [key, value] string pairs.", suggested_fix=f"Provide string pairs for {path}.{key}.")
            out.append((item[0], item[1]))
        return tuple(out)
    raise invalid_value_error(f"{path}.{key}", val, reason="Expected mapping or string pairs.", suggested_fix=f"Provide a mapping for {path}.{key}.")


def _q_weight_block(raw: JsonObject, path: str) -> tuple[int, int]:
    if "weight_block" not in raw or raw["weight_block"] is JsonNull.NULL:
        return (0, 0)
    val = raw["weight_block"]
    if not isinstance(val, list) or len(val) != 2 or type(val[0]) is not int or type(val[1]) is not int:
        raise invalid_value_error(f"{path}.weight_block", val, reason="Expected [int, int] weight_block.", suggested_fix="Pass a 2-element integer list.")
    return (val[0], val[1])


def _q_map(raw: JsonObject, key: str, path: str) -> JsonObject:
    if key not in raw or raw[key] is JsonNull.NULL:
        return {}
    val = raw[key]
    if not isinstance(val, dict):
        raise invalid_value_error(f"{path}.{key}", val, reason="Expected JSON object.", suggested_fix=f"Pass a mapping for {path}.{key}.")
    return val


def coerce_quant_spec(raw: QuantSpec | Mapping[str, JsonTree], path: str = "opt.quant") -> QuantSpec:
    """Coerce a structured ``QuantSpec`` or mapping (preserving exclusions/category_overrides)."""
    if isinstance(raw, QuantSpec):
        return raw
    obj = as_str_map(raw, path)
    unknown = sorted(obj.keys() - _QUANT_SPEC_ALLOWED_KEYS)
    if unknown:
        raise invalid_value_error(
            path, unknown, reason=f"Unknown QuantSpec fields: {', '.join(unknown)}.",
            suggested_fix="Use canonical QuantSpec keys (name, weight_format, exclusions, category_overrides, ...).",
        )
    name = _q_str(obj, "name", "", path).strip()
    if not name:
        raise invalid_value_error(f"{path}.name", obj.get("name"), reason="Structured QuantSpec requires a non-empty 'name'.", suggested_fix=f"Set {path}.name to the quantization recipe name.")
    excl = _q_str_tuple(obj, "exclusions", path)
    float_excl = _q_str_tuple(obj, "float_exclusions", path)
    merged_excl = tuple(dict.fromkeys((*excl, *float_excl), False))
    exp_overrides: JsonValue = obj["expert_quant_overrides"] if ("expert_quant_overrides" in obj and obj["expert_quant_overrides"] is not JsonNull.NULL) else []
    try:
        return QuantSpec(
            name=name,
            weight_format=_q_str(obj, "weight_format", "bf16", path),
            activation_format=_q_str(obj, "activation_format", "", path),
            expert_weight_format=_q_str(obj, "expert_weight_format", "bf16", path),
            weight_block=_q_weight_block(obj, path),
            expert_block=_q_int(obj, "expert_block", MX_SCALE_GROUP_SIZE, path),
            scale_format=_q_str(obj, "scale_format", "fp32", path),
            scale_bytes=_q_float(obj, "scale_bytes", _DEFAULT_SCALE_BYTES, path),
            kv_dtype=_q_str(obj, "kv_dtype", "bf16", path),
            index_dtype=_q_str(obj, "index_dtype", "int8", path),
            index_scale_dtype=_q_str(obj, "index_scale_dtype", "fp16", path),
            exclusions=merged_excl,
            engram_table_mode=_q_str(obj, "engram_table_mode", "device_bf16", path),
            source=_q_str_pairs(obj, "source", path),
            notes=_q_str_tuple(obj, "notes", path),
            activation_group_size=_q_int(obj, "activation_group_size", 0, path),
            activation_scale_format=_q_str(obj, "activation_scale_format", "", path),
            activation_scale_pack=_q_int(obj, "activation_scale_pack", 1, path),
            category_overrides=category_overrides_from_mapping(_q_map(obj, "category_overrides", path)),
            native_format=_q_str(obj, "native_format", "bf16", path),
            int8_weight_metadata=_q_str(obj, "int8_weight_metadata", "scale_offset", path),
            runtime_weight_scale_format=_q_str(obj, "runtime_weight_scale_format", "", path),
            runtime_weight_scale_bytes=_q_float(obj, "runtime_weight_scale_bytes", 0.0, path),
            runtime_activation_scale_format=_q_str(obj, "runtime_activation_scale_format", "", path),
            runtime_int8_weight_metadata=_q_str(obj, "runtime_int8_weight_metadata", "", path),
            output_format=_q_str(obj, "output_format", "", path),
            norm_storage=_q_str_pairs(obj, "norm_storage", path),
            norm_runtime=_q_str_pairs(obj, "norm_runtime", path),
            layer_quant_overrides=layer_overrides_from_mapping(_q_map(obj, "layer_quant_overrides", path)),
            weight_symmetric=_q_bool(obj, "weight_symmetric", True, path),
            expert_quant_count=_q_int(obj, "expert_quant_count", 0, path),
            expert_quant_overrides=exp_overrides,
            explicit_weight_categories=_q_str_tuple(obj, "explicit_weight_categories", path),
        )
    except (ModelingError, ValueError) as exc:
        raise invalid_value_error(path, obj, reason=f"Invalid structured QuantSpec: {exc}", suggested_fix="Provide valid QuantSpec fields.") from exc


CANONICAL_QUANT_PRESETS: Final[tuple[str, ...]] = (
    "bf16",
    "fp16",
    "w8a8",
    "w8a8_dynamic",
    "w4a8",
    "w4a8_dynamic",
    "w4a16",
    "w8a16",
    "fp8",
    "mxfp8",
    "mxfp4",
    "fp4_e2m1",
    "hif8",
)


_QUANT_SPEC_CANONICAL_TOKENS: Final[Mapping[str, str]] = MappingProxyType({
    "w8a8_mxfp8+w4a8_mxfp": "mxfp8_mxfp4",
    "w4a8_mxfp": "mxfp8_mxfp4",
    "w8a8_mxfp8": "mxfp8",
    "w8a8+w8a8_dynamic": "w8a8_dynamic",
    "w8a8c8": "w8a8",
    "w4a4_mxfp4": "mxfp4",
})


def canonical_weight_preset(recipe: str) -> str:
    """Resolve a weight-only catalog choice. KV precision is a separate input."""
    key = recipe.strip().lower()
    if key.endswith("c8"):
        return ""
    if key in _QUANT_SPEC_CANONICAL_TOKENS:
        key = _QUANT_SPEC_CANONICAL_TOKENS[key]
    return key if key in CANONICAL_QUANT_PRESETS else ""


def canonical_quant_token_for_spec(qspec: QuantSpec) -> str:
    """Derive canonical resolver quant token from a structured ``QuantSpec`` without losing its detail."""
    raw = qspec.name.strip().lower()
    wf = qspec.weight_format.strip().lower()
    ef = qspec.expert_weight_format.strip().lower()
    if wf in {"fp8_e4m3", "mxfp8"} and ef in {"mxfp4", "fp4_e2m1"}:
        return "mxfp8_mxfp4"
    preset = canonical_weight_preset(raw)
    if preset:
        return preset
    # Composite recipes (including a KV suffix) can be normalized only
    # here, with the full quantization specification still available.
    if raw in _QUANT_SPEC_CANONICAL_TOKENS:
        return _QUANT_SPEC_CANONICAL_TOKENS[raw]
    return raw


def coerce_inline_model_config(raw: Mapping[str, JsonTree], path: str = "model") -> tuple[str, JsonObject]:
    """Validate an inline HuggingFace ``config.json`` dict and derive its canonical name."""
    obj = as_str_map(raw, path)
    if not obj:
        raise invalid_value_error(path, raw, reason="Inline HF model config cannot be empty.", suggested_fix="Provide a non-empty HF config.json mapping.")
    name = ""
    if "model_type" in obj and isinstance(obj["model_type"], str) and obj["model_type"].strip():
        name = obj["model_type"].strip()
    elif "architectures" in obj and isinstance(obj["architectures"], list) and obj["architectures"] and isinstance(obj["architectures"][0], str) and obj["architectures"][0].strip():
        name = obj["architectures"][0].strip()
    elif "_name_or_path" in obj and isinstance(obj["_name_or_path"], str) and obj["_name_or_path"].strip():
        name = obj["_name_or_path"].strip()
    if not name:
        raise invalid_value_error(path, obj, reason="Inline HF config requires 'model_type', 'architectures', or '_name_or_path'.", suggested_fix="Include 'model_type' or 'architectures' in inline HF config.")
    return name, obj


def require_str_pairs(value: tuple[tuple[str, str], ...] | UnsetType, path: str) -> None:
    if value is UNSET:
        return
    seen: set[str] = set()
    for key, item in value:
        if not key.strip() or not isinstance(item, str) or key in seen:
            raise invalid_value_error(
                path,
                (key, item),
                reason="Entries must have unique non-empty string keys and string values.",
                suggested_fix=f"Provide unique (key, str) pairs for {path}.",
            )
        seen.add(key)


def require_float_pairs(value: tuple[tuple[str, float], ...] | UnsetType, path: str) -> None:
    if value is UNSET:
        return
    seen: set[str] = set()
    for key, num in value:
        if not key.strip() or type(num) not in (int, float) or not math.isfinite(float(num)) or key in seen:
            raise invalid_value_error(
                path,
                (key, num),
                reason="Entries must have unique non-empty string keys and finite numeric values.",
                suggested_fix=f"Provide unique (key, float) pairs for {path}.",
            )
        seen.add(key)


def wire_maybe(value: Maybe[bool | int | float | str]) -> JsonValue:
    return {UNSET_WIRE_MARKER: True} if value is UNSET else value


def wire_int_tuple(value: Maybe[tuple[int, ...]]) -> JsonValue:
    if value is UNSET:
        return {UNSET_WIRE_MARKER: True}
    items: list[JsonValue] = list(value)
    return items


def wire_str_set(value: Maybe[frozenset[str]]) -> JsonValue:
    if value is UNSET:
        return {UNSET_WIRE_MARKER: True}
    items: list[JsonValue] = list(sorted(value))
    return items


def wire_pairs_int(value: Maybe[tuple[tuple[str, int], ...]]) -> JsonValue:
    if value is UNSET:
        return {UNSET_WIRE_MARKER: True}
    items: list[JsonValue] = [[k, v] for k, v in sorted(value)]
    return items


def wire_pairs_str(value: Maybe[tuple[tuple[str, str], ...]]) -> JsonValue:
    if value is UNSET:
        return {UNSET_WIRE_MARKER: True}
    items: list[JsonValue] = [[k, v] for k, v in sorted(value)]
    return items


def wire_pairs_float(value: Maybe[tuple[tuple[str, float], ...]]) -> JsonValue:
    if value is UNSET:
        return {UNSET_WIRE_MARKER: True}
    items: list[JsonValue] = [[k, float(v)] for k, v in sorted(value)]
    return items


def coerce_int_pairs(
    raw: Mapping[str, int] | Sequence[tuple[str, int]] | UnsetType | KeepType,
) -> tuple[tuple[str, int], ...] | UnsetType | KeepType:
    if isinstance(raw, (KeepType, UnsetType)):
        return raw
    if isinstance(raw, Mapping):
        return tuple(sorted((str(k), v) for k, v in raw.items()))
    return tuple(raw)


def coerce_str_pairs(
    raw: Mapping[str, str] | Sequence[tuple[str, str]] | UnsetType | KeepType,
) -> tuple[tuple[str, str], ...] | UnsetType | KeepType:
    if isinstance(raw, (KeepType, UnsetType)):
        return raw
    if isinstance(raw, Mapping):
        return tuple(sorted((str(k), str(v)) for k, v in raw.items()))
    return tuple(raw)


def coerce_float_pairs(
    raw: Mapping[str, float] | Sequence[tuple[str, float]] | UnsetType | KeepType,
) -> tuple[tuple[str, float], ...] | UnsetType | KeepType:
    if isinstance(raw, (KeepType, UnsetType)):
        return raw
    if isinstance(raw, Mapping):
        return tuple(sorted((str(k), float(v)) for k, v in raw.items()))
    return tuple(raw)


def is_absent(raw: Mapping[str, _V], key: str) -> bool:
    return key not in raw or raw[key] is None or raw[key] is JsonNull.NULL


def as_str_map(raw: _V, path: str) -> JsonObject:
    try:
        return normalize_json_object(raw, path=path)
    except (ModelingError, ValueError) as exc:
        raise invalid_value_error(
            path, raw, reason=f"Expected mapping object: {exc}", suggested_fix=f"Provide an object for {path}.",
        ) from exc


def req_str(raw: Mapping[str, _V], key: str, path: str) -> str:
    val = raw.get(key)
    if not isinstance(val, str):
        raise invalid_value_error(path, val, reason="Expected string.", suggested_fix=f"Provide a string for {path}.")
    return val


def req_int(raw: Mapping[str, _V], key: str, path: str) -> int:
    val = raw.get(key)
    if type(val) is not int:
        raise invalid_value_error(path, val, reason="Expected strict integer (not bool).", suggested_fix=f"Provide an int for {path}.")
    return val


def req_bool(raw: Mapping[str, _V], key: str, path: str) -> bool:
    val = raw.get(key)
    if type(val) is not bool:
        raise invalid_value_error(path, val, reason="Expected strict boolean.", suggested_fix=f"Provide true/false for {path}.")
    return val


def req_float(raw: Mapping[str, _V], key: str, path: str) -> float:
    val = raw.get(key)
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
        return float(val)
    raise invalid_value_error(path, val, reason="Expected finite number.", suggested_fix=f"Provide a finite number for {path}.")


def req_map(raw: Mapping[str, _V], key: str, path: str) -> JsonObject:
    return as_str_map(raw.get(key), path)


def req_seq(raw: Mapping[str, _V], key: str, path: str) -> list[JsonValue]:
    val = raw.get(key)
    try:
        norm = normalize_json(val, path=path)
    except ValueError as exc:
        raise invalid_value_error(
            path, val, reason=f"Expected array: {exc}", suggested_fix=f"Provide a list for {path}.",
        ) from exc
    if not isinstance(norm, list):
        raise invalid_value_error(path, val, reason="Expected array.", suggested_fix=f"Provide a list for {path}.")
    return norm


def opt_str(raw: Mapping[str, _V], key: str, path: str) -> Maybe[str]:
    return UNSET if is_absent(raw, key) else req_str(raw, key, path)


def opt_int(raw: Mapping[str, _V], key: str, path: str) -> Maybe[int]:
    return UNSET if is_absent(raw, key) else req_int(raw, key, path)


def opt_bool(raw: Mapping[str, _V], key: str, path: str) -> Maybe[bool]:
    return UNSET if is_absent(raw, key) else req_bool(raw, key, path)


def opt_float(raw: Mapping[str, _V], key: str, path: str) -> Maybe[float]:
    return UNSET if is_absent(raw, key) else req_float(raw, key, path)


def opt_int_tuple(raw: Mapping[str, _V], key: str, path: str) -> Maybe[tuple[int, ...]]:
    if is_absent(raw, key):
        return UNSET
    seq = req_seq(raw, key, path)
    out: list[int] = []
    for idx, item in enumerate(seq):
        if type(item) is not int:
            raise invalid_value_error(f"{path}[{idx}]", item, reason="Expected integer.", suggested_fix="Pass integers only.")
        out.append(item)
    return tuple(out)


def opt_str_set(raw: Mapping[str, _V], key: str, path: str) -> Maybe[frozenset[str]]:
    if is_absent(raw, key):
        return UNSET
    seq = req_seq(raw, key, path)
    out: list[str] = []
    for idx, item in enumerate(seq):
        if not isinstance(item, str):
            raise invalid_value_error(f"{path}[{idx}]", item, reason="Expected string.", suggested_fix="Pass string items.")
        out.append(item)
    return frozenset(out)


def opt_int_pairs(raw: Mapping[str, _V], key: str, path: str) -> Maybe[tuple[tuple[str, int], ...]]:
    if is_absent(raw, key):
        return UNSET
    mapping = req_map(raw, key, path)
    return tuple(sorted((k, req_int(mapping, k, f"{path}.{k}")) for k in mapping))


def opt_str_pairs(raw: Mapping[str, _V], key: str, path: str) -> Maybe[tuple[tuple[str, str], ...]]:
    if is_absent(raw, key):
        return UNSET
    mapping = req_map(raw, key, path)
    return tuple(sorted((k, req_str(mapping, k, f"{path}.{k}")) for k in mapping))


def opt_float_pairs(raw: Mapping[str, _V], key: str, path: str) -> Maybe[tuple[tuple[str, float], ...]]:
    if is_absent(raw, key):
        return UNSET
    mapping = req_map(raw, key, path)
    return tuple(sorted((k, req_float(mapping, k, f"{path}.{k}")) for k in mapping))


def narrow_literal(raw: Mapping[str, _V], key: str, table: Mapping[str, _T], path: str) -> _T:
    token = req_str(raw, key, path)
    matched = table.get(token)
    if matched is None:
        choices = ", ".join(sorted(table))
        raise invalid_value_error(path, token, reason=f"Unsupported value {token!r}.", suggested_fix=f"Choose from: {choices}.")
    return matched


def put_scalars(out: JsonObject, pairs: Sequence[tuple[str, Maybe[bool | int | float | str]]]) -> None:
    for key, val in pairs:
        if not isinstance(val, UnsetType):
            out[key] = val


def put_pairs_int(out: JsonObject, key: str, val: Maybe[tuple[tuple[str, int], ...]]) -> None:
    if not isinstance(val, UnsetType):
        out[key] = {k: v for k, v in sorted(val)}


def put_pairs_str(out: JsonObject, key: str, val: Maybe[tuple[tuple[str, str], ...]]) -> None:
    if not isinstance(val, UnsetType):
        out[key] = {k: v for k, v in sorted(val)}


def put_pairs_float(out: JsonObject, key: str, val: Maybe[tuple[tuple[str, float], ...]]) -> None:
    if not isinstance(val, UnsetType):
        out[key] = {k: float(v) for k, v in sorted(val)}
