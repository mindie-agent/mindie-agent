# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Framework serving boundary and shared structural stack-adapter helpers."""
from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from functools import cache
from pathlib import Path
from typing import Literal, TypedDict, TypeVar

from mindie_agent.sim.catalog.checkpoint_reader import resolve_checkpoint_tensor_tag
from mindie_agent.sim.feature_mechanisms import read_stack_manifest
from mindie_agent.sim.ir.stack_protocol import ServingStackAdapter as ServingStackAdapter
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonObject, JsonValue, Slot
from mindie_agent.sim.schema.checkpoint import CheckpointQuantMap, ModelScope, TensorQuantRule
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import wire_array
from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
from mindie_agent.sim.schema.stack import (
    STACK_TRACKS,
    WORK_UNIT_KINDS,
    WORKLOAD_DOMAINS,
    CaptureBucketRule,
    CaptureMode,
    IterationSchedulerState,
    StackCapabilitySpec,
    StackValue,
    resolve_synthetic_preset_tag,
)

__all__ = ["ServingStackAdapter"]


_EXPERT_FULL_ENUM_LIMIT = 16
_EXPERT_ID_RE = re.compile(r"\.experts\.(\d+)\.")


_DIT_LAYER_ROLES: tuple[str, ...] = (
    "attn.qkv_proj",
    "attn.o_proj",
    "ffn.fc1",
    "ffn.fc2",
    "adaln.modulation",
)
_GQA_ATTN_ROLES: tuple[str, ...] = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
)
_MLA_Q_LORA_ATTN_ROLES: tuple[str, ...] = (
    "self_attn.q_a_proj",
    "self_attn.q_b_proj",
    "self_attn.kv_a_proj_with_mqa",
    "self_attn.kv_b_proj",
    "self_attn.o_proj",
)
_MLA_DIRECT_ATTN_ROLES: tuple[str, ...] = (
    "self_attn.q_proj",
    "self_attn.kv_a_proj_with_mqa",
    "self_attn.kv_b_proj",
    "self_attn.o_proj",
)
_GDN_ATTN_ROLES: tuple[str, ...] = (
    "linear_attn.in_proj_qkv",
    "linear_attn.in_proj_z",
    "linear_attn.in_proj_b",
    "linear_attn.in_proj_a",
    "linear_attn.out_proj",
)
_KDA_ATTN_ROLES: tuple[str, ...] = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.b_proj",
    "self_attn.f_a_proj",
    "self_attn.f_b_proj",
    "self_attn.g_proj",
    "self_attn.o_proj",
)
_KDA_GATED_ATTN_ROLES: tuple[str, ...] = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.b_proj",
    "self_attn.f_a_proj",
    "self_attn.g_a_proj",
    "self_attn.f_b_proj",
    "self_attn.g_b_proj",
    "self_attn.o_proj",
)
_DENSE_MLP_ROLES: tuple[str, ...] = (
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)
_SHARED_EXPERT_ROLES: tuple[str, ...] = (
    "mlp.shared_experts.gate_proj",
    "mlp.shared_experts.up_proj",
    "mlp.shared_experts.down_proj",
)
_EXPERT_PROJECTION_SUFFIXES: tuple[str, ...] = ("gate_proj", "up_proj", "down_proj")


_cache_builtin_manifest: Callable[[Callable[[Path, str], JsonObject]], Callable[[Path, str], JsonObject]] = cache


@_cache_builtin_manifest
def load_builtin_manifest(path: Path, stack_id: str) -> JsonObject:
    data = read_stack_manifest(path)
    if data.get("stack_id") != stack_id:
        raise ModelingError(f"{stack_id.replace('-', '_')}_manifest_invalid")
    return data


_Label = TypeVar("_Label", bound=str)


def manifest_labels(value: JsonValue, field: str) -> tuple[str, ...]:
    out: list[str] = []
    for label in wire_array(value, f"stack_manifest_array_invalid:{field}"):
        if not isinstance(label, str):
            raise ModelingError(f"stack_manifest_text_invalid:{field}:{label!r}")
        out.append(label)
    return tuple(out)


def stack_label(value: str, allowed: frozenset[_Label], field: str) -> _Label:
    for label in allowed:
        if label == value:
            return label
    raise ModelingError(f"stack_manifest_label_invalid:{field}:{value!r}")


def manifest_capabilities(raw: Mapping[str, JsonValue]) -> StackCapabilitySpec:
    def labels(field: str) -> tuple[str, ...]:
        return manifest_labels(raw[field], field)

    return StackCapabilitySpec(
        stack_id=str(raw["stack_id"]),
        manifest_revision=str(raw["manifest_revision"]),
        supported_domains=tuple(stack_label(label, WORKLOAD_DOMAINS, "supported_domains") for label in labels("supported_domains")),
        supported_work_units=tuple(stack_label(label, WORK_UNIT_KINDS, "supported_work_units") for label in labels("supported_work_units")),
        supported_hardware_backends=labels("supported_hardware_backends"),
        supported_phases=labels("supported_phases"),
        supported_checkpoint_formats=labels("supported_checkpoint_formats"),
        supported_tracks=tuple(stack_label(label, STACK_TRACKS, "supported_tracks") for label in labels("supported_tracks")),
        supported_recipe_ids=frozenset(manifest_labels(raw.get("supported_recipe_ids", []), "supported_recipe_ids")),
        has_launch_codec=bool(raw.get("has_launch_codec", False)),
        protocol_version=str(raw.get("protocol_version", "mindie-sim.stack-adapter/1")),
    )


def stack_integer(value: StackValue, code: str) -> int:
    if isinstance(value, (int, float, str)):
        return int(value)
    raise ModelingError(f"{code}:{value!r}")


def stack_partition(value: StackValue) -> Slot[tuple[int, ...]]:
    if value is JsonNull.NULL or not value:
        return EMPTY_SLOT
    if not isinstance(value, (tuple, list)):
        raise ModelingError(f"stack_pp_partition_invalid:{value!r}")
    return Slot.of(tuple(stack_integer(part, "stack_pp_partition_invalid") for part in value))


def ready_requests_by_priority(state: IterationSchedulerState) -> list[str]:
    priorities = dict(state.request_priorities)

    def key(request_id: str) -> tuple[int, str]:
        priority = priorities.get(request_id)
        return -(0 if priority is None else priority), request_id

    return sorted(state.ready_request_ids, key=key)


def native_float_dtype(model: ModelSpec, checkpoint: CheckpointQuantMap, *, error: str) -> str:
    dtype = str(checkpoint.native_float_dtype or model.activation_dtype or "").strip().lower()
    if not dtype:
        raise ModelingError(error)
    return {"bfloat16": "bf16", "float16": "fp16", "float32": "fp32"}.get(dtype, dtype)


def stack_layer_plans(model: ModelSpec) -> tuple[LayerPlan, ...]:
    if model.layer_plans:
        return model.layer_plans.layers
    mla = model.mla.value if model.mla.present else None
    return tuple(
        LayerPlan(
            index=idx,
            native_layer_id=idx,
            attention=model.attention,
            ffn=model.ffn,
            num_heads=model.num_heads,
            num_kv_heads=model.num_kv_heads or model.num_heads,
            head_dim=model.head_dim,
            q_lora_rank=mla.q_lora_rank if mla is not None else 0,
            kv_lora_rank=mla.kv_lora_rank if mla is not None else 0,
            qk_nope_head_dim=mla.qk_nope_head_dim if mla is not None else 0,
            qk_rope_head_dim=mla.qk_rope_head_dim if mla is not None else 0,
            v_head_dim=mla.v_head_dim if mla is not None else 0,
            num_experts=model.num_experts,
            top_k=model.top_k,
            num_shared_experts=model.num_shared_experts,
        )
        for idx in range(model.layers)
    )



class _TensorCoordinates(TypedDict):
    scope: ModelScope
    source_native_layer_id: Slot[int]
    expert_id: Slot[int]


def resolve_stack_tensor_quant(
    checkpoint: CheckpointQuantMap,
    tensor_path: str,
    *,
    scope: ModelScope = "target",
    source_native_layer_id: Slot[int] = EMPTY_SLOT,
    expert_id: Slot[int] = EMPTY_SLOT,
    probe_weight_alias: bool = True,
    use_synthetic_preset: bool = True,
    infer_tensor_coordinates: bool = True,
) -> tuple[str, Slot[TensorQuantRule]]:
    raw = str(tensor_path or "").strip()
    mod_path = raw[:-len(".weight")] if raw.endswith(".weight") else raw
    weight_path = f"{mod_path}.weight"
    coordinates: _TensorCoordinates = {
        "scope": scope,
        "source_native_layer_id": source_native_layer_id,
        "expert_id": expert_id,
    }
    probe_paths = tuple(dict.fromkeys((mod_path, weight_path if probe_weight_alias else raw), False))
    if probe_weight_alias:
        # The baseline adapters explicitly prioritize overrides on either spelling.
        for path in probe_paths:
            if (tag := checkpoint.resolve_exception_or_ignored(path, **coordinates)).found:
                return tag.value, EMPTY_SLOT
    index = checkpoint.rule_index
    for path in probe_paths:
        if not probe_weight_alias and (tag := checkpoint.resolve_exception_or_ignored(path, **coordinates)).found:
            return tag.value, EMPTY_SLOT
        match = index.resolve_rule(path, **coordinates)
        if match.found:
            return match.value.raw_tag, Slot.of(match.value)
    if checkpoint.source_format == "unquantized_native":
        return "FLOAT", EMPTY_SLOT
    if checkpoint.source_format == "hf_quantization_config":
        # The HF fallback selects literal patterns regardless of rule presence.
        if "experts" in mod_path.lower().split("."):
            for positions, patterns in index.rules_wc.get(3) or ():
                if positions == (1,) and (bucket := patterns.get(("experts",))) is not None:
                    rule = bucket.first[1]
                    return rule.raw_tag, Slot.of(rule)
        for positions, patterns in index.rules_wc.get(1) or ():
            if not positions and (bucket := patterns.get(())) is not None:
                rule = bucket.first[1]
                return rule.raw_tag, Slot.of(rule)
    if infer_tensor_coordinates:
        for path in probe_paths if probe_weight_alias else (tensor_path,):
            if (inferred_tag := resolve_checkpoint_tensor_tag(
                checkpoint, path, scope=Slot.of(scope), source_native_layer_id=source_native_layer_id,
                expert_id=expert_id,
            )).present:
                return inferred_tag.value, EMPTY_SLOT
    elif (tag := checkpoint.resolve_raw_tag(tensor_path, **coordinates)).found:
        return tag.value, EMPTY_SLOT
    if use_synthetic_preset and checkpoint.source_format == "explicit_synthetic_preset" and checkpoint.model_quant_type:
        return (
            resolve_synthetic_preset_tag(
                checkpoint.model_quant_type, is_routed_expert=expert_id.present,
            ),
            EMPTY_SLOT,
        )
    return (checkpoint.model_quant_type or "FLOAT"), EMPTY_SLOT



def _expert_boundary_ids(checkpoint: CheckpointQuantMap, num_experts: int) -> tuple[int, ...]:
    count = max(1, int(num_experts))
    if count <= _EXPERT_FULL_ENUM_LIMIT:
        return tuple(range(count))
    ids: set[int] = {0, 1, count - 1}
    for exc in checkpoint.layer_exceptions:
        for val in exc.expert_indices:
            if 0 <= val < count:
                ids.add(val)
        for match in _EXPERT_ID_RE.finditer(exc.pattern):
            val = int(match.groups("")[0])
            if 0 <= val < count:
                ids.add(val)
    for entry in checkpoint.ignored_modules:
        for match in _EXPERT_ID_RE.finditer(entry):
            val = int(match.groups("")[0])
            if 0 <= val < count:
                ids.add(val)
    for rule in checkpoint.rules:
        for match in _EXPERT_ID_RE.finditer(rule.pattern):
            val = int(match.groups("")[0])
            if 0 <= val < count:
                ids.add(val)
        if rule.presence.present:
            present = [v for v in rule.presence.value.expert_indices if 0 <= v < count]
            if present:
                ids.add(min(present))
                ids.add(max(present))
    return tuple(sorted(ids))



def checkpoint_layer_prefix(checkpoint: CheckpointQuantMap, *, is_diffusion: bool) -> str:
    if is_diffusion:
        return "transformer_blocks"
    for candidate in ("model.language_model.layers", "language_model.model.layers", "model.layers"):
        marker = candidate + "."
        if any(r.pattern.startswith(marker) for r in checkpoint.rules) or any(
            e.pattern.startswith(marker) for e in checkpoint.layer_exceptions
        ):
            return candidate
    return "model.layers"



def checkpoint_layer_roles(
    plan: LayerPlan, checkpoint: CheckpointQuantMap, *, is_diffusion: bool, recurrent_roles: bool = True,
) -> list[tuple[str, Slot[int]]]:
    if is_diffusion:
        return [(role, EMPTY_SLOT) for role in _DIT_LAYER_ROLES]
    attn = str(plan.attention or "").lower()
    if attn == "mla":
        attn_roles = _MLA_Q_LORA_ATTN_ROLES if int(plan.q_lora_rank or 0) > 0 else _MLA_DIRECT_ATTN_ROLES
    elif recurrent_roles and attn == "gdn":
        attn_roles = _GDN_ATTN_ROLES
    elif recurrent_roles and attn == "kda":
        attn_roles = _KDA_GATED_ATTN_ROLES if int(plan.gate_rank or 0) > 0 else _KDA_ATTN_ROLES
    else:
        attn_roles = _GQA_ATTN_ROLES
    roles: list[tuple[str, Slot[int]]] = [(role, EMPTY_SLOT) for role in attn_roles]
    if str(plan.ffn or "").lower() == "moe" and int(plan.num_experts or 0) > 0:
        for eid in _expert_boundary_ids(checkpoint, int(plan.num_experts)):
            for suffix in _EXPERT_PROJECTION_SUFFIXES:
                roles.append((f"mlp.experts.{eid}.{suffix}", Slot.of(eid)))
        if int(plan.num_shared_experts or 0) > 0:
            roles.extend((role, EMPTY_SLOT) for role in _SHARED_EXPERT_ROLES)
    else:
        roles.extend((role, EMPTY_SLOT) for role in _DENSE_MLP_ROLES)
    return roles



def stars_replay_mode(
    capture_rule: Slot[CaptureBucketRule], fallback_mode: CaptureMode,
) -> Literal["eager", "captured_segment", "full_graph"]:
    mode = capture_rule.value.mode if capture_rule.present else fallback_mode
    has_full = bool(capture_rule.value.full_keys) if capture_rule.present else (mode in {"full", "decode_only_graph_capture", "full_and_piecewise"})
    has_pw = bool(capture_rule.value.piecewise_keys) if capture_rule.present else (mode in {"piecewise", "full_and_piecewise"})
    if mode == "none":
        return "eager"
    if mode in {"full", "decode_only_graph_capture"}:
        return "full_graph" if has_full else "eager"
    if mode in {"piecewise", "full_and_piecewise"}:
        if has_pw:
            return "captured_segment"
        if mode == "full_and_piecewise" and has_full:
            return "full_graph"
        return "eager"
    return "eager"



def positive_option_int(value: JsonValue, code: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ModelingError(f"{code}:{value!r}")
    return int(value)

