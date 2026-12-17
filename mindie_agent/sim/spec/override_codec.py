# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Typed parsing and override application for ``SimulationSpec`` sections.

[Role] Validate and apply structured section/dotted overrides and parse launch
  scalar tokens (int/float/bool/enum/JSON) with zero-Any strict static typing.
[Invariants] Strictly L0; rejects retired historical names and unknown keys via
  ``SimDiagnosticError`` with close-match or canonical-name suggestions.
[Timeouts & Locks] Pure stdlib parsing; no I/O or locks.
[Side-Effect Policy] None.
"""
from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Final, TypeVar

from mindie_agent.sim.ir.bindings import ModelingError
from mindie_agent.sim.ir.total_values import JsonNull, JsonValue
from mindie_agent.sim.schema.json_wire import (
    normalize_json,
    normalize_json_object,
    parse_json,
    project_json,
)
from mindie_agent.sim.schema.model_types import QuantSpec

from .diagnostics import invalid_value_error, unknown_field_error, validate_allowed_keys
from .receipt import ResolvedFieldEntry
from .types import (
    AdmissionTier,
    CollectiveStartupMode,
    FeatureTrackKind,
    GraphCaptureMode,
    HcclExpansionMode,
    InlineModelConfig,
    MatrixComputePolicy,
    MoeCommModeKind,
    MoeRoutingAssumptionKind,
    SimulationSpec,
    SpeculationMethod,
    TaskQueueLevelSpec,
    WorkloadRole,
)
from .validation import (
    COLLECTIVE_STARTUP_MODES,
    FEATURE_TRACKS,
    GRAPH_CAPTURE_MODES,
    HCCL_EXPANSION_MODES,
    MATRIX_COMPUTE_POLICIES,
    MOE_COMM_MODES,
    MOE_ROUTING_ASSUMPTIONS,
    SPECULATION_METHOD_ALIASES,
    WORKLOAD_ROLES,
    as_str_map,
    coerce_quant_spec,
    normalize_speculation_method,
)

_TRUE_TOKENS: Final[frozenset[str]] = frozenset({"1", "true", "yes", "on"})
_FALSE_TOKENS: Final[frozenset[str]] = frozenset({"0", "false", "no", "off"})

GRAPH_MODE_ALIASES: Final[Mapping[str, GraphCaptureMode]] = MappingProxyType({
    "none": "eager",
    "eager": "eager",
    "piecewise": "piecewise",
    "full": "full",
    "full_decode_only": "full_decode_only",
    "decode_only_graph_capture": "full_decode_only",
    "full_and_piecewise": "full_and_piecewise",
})
ROLE_ALIASES: Final[Mapping[str, WorkloadRole]] = MappingProxyType({
    "colocated": "colocated",
    "unified": "unified",
    "hybrid": "colocated",
    "pd_prefill": "pd_prefill",
    "prefill": "prefill",
    "kv_producer": "pd_prefill",
    "pd_decode": "pd_decode",
    "decode": "decode",
    "kv_consumer": "pd_decode",
    "pd_disaggregated": "pd_disaggregated",
    "disaggregated": "pd_disaggregated",
    "kv_both": "pd_disaggregated",
    "diffusion": "diffusion",
})
SPEC_METHOD_ALIASES: Final[Mapping[str, SpeculationMethod]] = SPECULATION_METHOD_ALIASES
SECTION_VALID_KEYS: Final[Mapping[str, frozenset[str]]] = MappingProxyType({
    "hardware": frozenset({"sku", "num_devices", "ranks_per_node", "topology_preset", "superpod_size"}),
    "parallel": frozenset({
        "tp", "dp", "ep", "pp", "pcp", "dcp", "sp", "pp_layer_partition", "scoped_tp",
        "shared_expert_dp", "redundant_experts_per_rank", "linear_sharding",
        "pcp_o_proj_weight_sharding", "dcp_q_replicate",
    }),
    "env": frozenset({
        "stack", "stack_pin", "cann_version", "hccl_op_expansion_mode", "hccl_algorithms",
        "hccl_buffsize_mib", "hccl_buffsize_ep_mib", "hccl_intra_roce_enable",
        "hccl_intra_pcie_enable", "task_queue_level", "allocator_settings",
        "installed_providers", "provider_evidence",
    }),
    "opt": frozenset({
        "quant", "quant_spec", "kv_cache_dtype", "indexer_kv_dtype", "graph_capture",
        "cudagraph_capture_sizes", "torch_compile", "npugraph_ex", "enable_super_kernel",
        "flashcomm1", "fused_mc2", "prefill_mc2", "force_eplb", "mlapo",
        "multistream_shared_expert", "mix_placement", "sfa_dcp_sharded_indexer",
        "moe_comm_mode", "engram_cpu_offload", "sparse_kv_offload", "feature_track",
    }),
    "speculation": frozenset({
        "method", "draft_model", "proposal_tokens", "acceptance_length",
        "observed_acceptance_length", "draft_max_model_len", "draft_enforce_eager",
        "recover_ssm", "allow_synthetic_gqa_draft",
    }),
    "workload": frozenset({
        "prompt_tokens", "output_tokens", "concurrency", "prefix_tokens", "arrival_gap_ms",
        "block_size", "max_model_len", "max_num_seqs", "max_num_batched_tokens",
        "chunked_prefill", "async_scheduling", "role", "ttft_slo_ms", "tpot_slo_ms",
        "pd_kv_transfer", "prefix_cache", "moe_routing_assumption", "moe_routing_phase",
    }),
    "expert": frozenset({
        "layers", "n_routed_experts", "num_experts_per_tok", "promote_dense_to_moe",
        "language_model_only", "collective_startup_mode", "matrix_compute_policy",
        "hardware_derivation", "fabric_overrides", "diffusion_options",
    }),
})
ALL_DOTTED_KEYS: Final[tuple[str, ...]] = tuple(
    sorted(f"{sec}.{key}" for sec, keys in SECTION_VALID_KEYS.items() for key in keys)
)


_V = TypeVar("_V")


def _replace_json_nulls(value: JsonValue) -> JsonValue:
    if value is JsonNull.NULL:
        return ""
    if isinstance(value, dict):
        return {k: _replace_json_nulls(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_replace_json_nulls(v) for v in value]
    return value


def parse_int_token(raw: _V, path: str) -> int:
    match raw:
        case bool():
            pass
        case int():
            return raw
        case str():
            try:
                return int(raw.strip())
            except ValueError as exc:
                raise invalid_value_error(
                    path, raw, reason="Expected integer value.", suggested_fix=f"Pass an integer for {path}.",
                ) from exc
    raise invalid_value_error(
        path, raw, reason="Expected integer value.", suggested_fix=f"Pass an integer for {path}.",
    )


def parse_float_token(raw: _V, path: str) -> float:
    match raw:
        case bool():
            pass
        case int() | float():
            return float(raw)
        case str():
            try:
                return float(raw.strip())
            except ValueError as exc:
                raise invalid_value_error(
                    path, raw, reason="Expected numeric value.", suggested_fix=f"Pass a float for {path}.",
                ) from exc
    raise invalid_value_error(
        path, raw, reason="Expected numeric value.", suggested_fix=f"Pass a float for {path}.",
    )


def parse_bool_token(raw: _V, path: str) -> bool:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        token = raw.strip().lower()
        if token in _TRUE_TOKENS:
            return True
        if token in _FALSE_TOKENS:
            return False
    raise invalid_value_error(
        path, raw, reason="Expected boolean value.", suggested_fix=f"Use true/false or 1/0 for {path}.",
    )


def _normalize_override_container(raw: _V, path: str, expected: str) -> JsonValue:
    try:
        return normalize_json(raw, path=path)
    except ValueError as exc:
        raise invalid_value_error(
            path, raw, reason=f"Expected {expected}: {exc}", suggested_fix=f"Pass a valid value for {path}.",
        ) from exc


def _parse_int_mapping(raw: _V, path: str) -> dict[str, int]:
    norm = _normalize_override_container(raw, path, "integer mapping")
    if isinstance(norm, dict):
        return {k: parse_int_token(v, f"{path}.{k}") for k, v in norm.items()}
    if isinstance(norm, list):
        out: dict[str, int] = {}
        for item in norm:
            if not isinstance(item, list) or len(item) != 2:
                raise invalid_value_error(
                    path, raw, reason="Expected mapping or (key, int) pairs.", suggested_fix=f"Pass a mapping for {path}.",
                )
            k_str = str(item[0])
            out[k_str] = parse_int_token(item[1], f"{path}.{k_str}")
        return out
    raise invalid_value_error(path, raw, reason="Expected integer mapping.", suggested_fix=f"Pass a mapping for {path}.")


def _parse_str_mapping(raw: _V, path: str) -> dict[str, str]:
    norm = _normalize_override_container(raw, path, "string mapping")
    if isinstance(norm, dict):
        return {k: str(v) for k, v in norm.items()}
    if isinstance(norm, list):
        out: dict[str, str] = {}
        for item in norm:
            if not isinstance(item, list) or len(item) != 2:
                raise invalid_value_error(
                    path, raw, reason="Expected string mapping or (key, str) pairs.",
                    suggested_fix=f"Pass a string mapping for {path}.",
                )
            out[str(item[0])] = str(item[1])
        return out
    raise invalid_value_error(path, raw, reason="Expected string mapping.", suggested_fix=f"Pass a mapping for {path}.")


def _parse_float_mapping(raw: _V, path: str) -> dict[str, float]:
    norm = _normalize_override_container(raw, path, "numeric mapping")
    if isinstance(norm, dict):
        return {k: parse_float_token(v, f"{path}.{k}") for k, v in norm.items()}
    if isinstance(norm, list):
        out: dict[str, float] = {}
        for item in norm:
            if not isinstance(item, list) or len(item) != 2:
                raise invalid_value_error(
                    path, raw, reason="Expected float mapping or (key, float) pairs.",
                    suggested_fix=f"Pass a numeric mapping for {path}.",
                )
            k_str = str(item[0])
            out[k_str] = parse_float_token(item[1], f"{path}.{k_str}")
        return out
    raise invalid_value_error(path, raw, reason="Expected numeric mapping.", suggested_fix=f"Pass a mapping for {path}.")


def parse_feature_track(raw: str, path: str) -> FeatureTrackKind:
    norm = raw.strip().lower()
    if norm == "eager":
        return "eager"
    if norm == "shipping":
        return "shipping"
    if norm == "proposed":
        return "proposed"
    if norm == "target":
        return "target"
    raise invalid_value_error(
        path, raw, reason=f"Unknown feature_track {raw!r}.",
        suggested_fix=f"Choose from: {', '.join(sorted(FEATURE_TRACKS))}.",
    )


def parse_collective_startup_mode(raw: str, path: str) -> CollectiveStartupMode:
    norm = raw.strip().lower()
    if norm == "calibrated":
        return "calibrated"
    if norm == "nominal":
        return "nominal"
    if norm == "zero":
        return "zero"
    raise invalid_value_error(
        path, raw, reason=f"Unknown collective_startup_mode {raw!r}.",
        suggested_fix=f"Choose from: {', '.join(sorted(COLLECTIVE_STARTUP_MODES))}.",
    )


def parse_moe_routing_assumption(raw: str, path: str) -> MoeRoutingAssumptionKind:
    norm = raw.strip().lower()
    if norm == "probabilistic":
        return "probabilistic"
    if norm == "continuous_balanced":
        return "continuous_balanced"
    if norm == "grouped_balanced":
        return "grouped_balanced"
    raise invalid_value_error(
        path, raw, reason=f"Unknown moe_routing_assumption {raw!r}.",
        suggested_fix=f"Choose from: {', '.join(sorted(MOE_ROUTING_ASSUMPTIONS))}.",
    )


def parse_matrix_compute_policy(raw: str, path: str) -> MatrixComputePolicy:
    norm = raw.strip().lower()
    if norm == "native":
        return "native"
    if norm == "fallback_bf16":
        return "fallback_bf16"
    if norm == "strict":
        return "strict"
    raise invalid_value_error(
        path, raw, reason=f"Unknown matrix_compute_policy {raw!r}.",
        suggested_fix=f"Choose from: {', '.join(sorted(MATRIX_COMPUTE_POLICIES))}.",
    )


def _parse_int_tuple(raw: _V, path: str) -> tuple[int, ...]:
    norm = _normalize_override_container(raw, path, "integer sequence")
    if not isinstance(norm, list):
        raise invalid_value_error(path, raw, reason="Expected integer sequence.", suggested_fix=f"Pass a list/tuple for {path}.")
    return tuple(parse_int_token(x, path) for x in norm)


def parse_json_mapping(raw: _V, path: str) -> dict[str, JsonValue]:
    if isinstance(raw, str):
        try:
            parsed = parse_json(raw)
        except ValueError as exc:
            raise invalid_value_error(
                path, raw, reason=f"Invalid JSON payload: {exc}", suggested_fix=f"Pass valid JSON object for {path}.",
            ) from exc
        if not isinstance(parsed, dict):
            raise invalid_value_error(
                path, raw, reason="Expected JSON object.", suggested_fix=f"Pass a JSON mapping for {path}.",
            )
        return parsed
    try:
        mapped = normalize_json_object(raw, path=path)
    except (ModelingError, ValueError) as exc:
        raise invalid_value_error(
            path, raw, reason=f"Expected JSON object or mapping: {exc}", suggested_fix=f"Pass a JSON mapping for {path}.",
        ) from exc
    return {k: _replace_json_nulls(v) for k, v in mapped.items()}


def parse_hccl_mode(raw: str, path: str) -> HcclExpansionMode:
    upper = raw.strip().upper()
    if upper == "AIV":
        return "AIV"
    if upper == "AI_CPU":
        return "AI_CPU"
    if upper == "CCU_SCHED":
        return "CCU_SCHED"
    if upper == "CCU_MS":
        return "CCU_MS"
    if upper == "SDMA":
        return "SDMA"
    if upper == "HOST":
        return "HOST"
    if upper == "HOST_TS":
        return "HOST_TS"
    raise invalid_value_error(
        path, raw, reason=f"Unknown HCCL expansion mode {raw!r}.",
        suggested_fix=f"Choose from: {', '.join(sorted(HCCL_EXPANSION_MODES))}.",
    )


def parse_task_queue_level(raw: _V, path: str) -> TaskQueueLevelSpec:
    lvl = parse_int_token(raw, path)
    if lvl == 0:
        return 0
    if lvl == 1:
        return 1
    if lvl == 2:
        return 2
    raise invalid_value_error(path, raw, reason="TASK_QUEUE_ENABLE must be 0, 1, or 2.", suggested_fix="Use 0, 1, or 2.")


def parse_graph_mode(raw: str, path: str) -> GraphCaptureMode:
    mapped = GRAPH_MODE_ALIASES.get(raw.strip().lower())
    if mapped is None:
        raise invalid_value_error(
            path, raw, reason=f"Unknown graph capture mode {raw!r}.",
            suggested_fix=f"Choose from: {', '.join(sorted(GRAPH_CAPTURE_MODES))}.",
        )
    return mapped


def parse_role(raw: str, path: str) -> WorkloadRole:
    mapped = ROLE_ALIASES.get(raw.strip().lower())
    if mapped is None:
        raise invalid_value_error(
            path, raw, reason=f"Unknown workload role {raw!r}.",
            suggested_fix=f"Choose from: {', '.join(sorted(WORKLOAD_ROLES))}.",
        )
    return mapped


def parse_spec_method(raw: str, path: str) -> SpeculationMethod:
    method, _ = normalize_speculation_method(raw, path)
    return method


def parse_moe_comm(raw: str, path: str) -> MoeCommModeKind:
    norm = raw.strip().lower()
    if norm == "auto":
        return "auto"
    if norm == "allgather":
        return "allgather"
    if norm == "alltoall":
        return "alltoall"
    if norm == "alltoallv":
        return "alltoallv"
    if norm == "mc2":
        return "mc2"
    if norm == "dynamic":
        return "dynamic"
    if norm == "ep_alltoall":
        return "ep_alltoall"
    raise invalid_value_error(
        path, raw, reason=f"Unknown moe_comm_mode {raw!r}.",
        suggested_fix=f"Choose from: {', '.join(sorted(MOE_COMM_MODES))}.",
    )


def _narrow_admission_tier(raw: str) -> AdmissionTier:
    if raw == "certified_shipping":
        return "certified_shipping"
    if raw == "structural_probe":
        return "structural_probe"
    if raw == "counterfactual_hypothesis":
        return "counterfactual_hypothesis"
    raise invalid_value_error(
        "admission_tier", raw, reason=f"Unknown admission_tier {raw!r}.",
        suggested_fix="Choose from: certified_shipping, structural_probe, counterfactual_hypothesis.",
    )


def apply_spec_overrides(
    spec: SimulationSpec,
    overrides: Mapping[str, _V],
    resolved: list[ResolvedFieldEntry],
) -> SimulationSpec:
    """Validate and apply nested section or dotted-key overrides onto ``SimulationSpec``."""
    valid_top = frozenset(SECTION_VALID_KEYS) | frozenset({"model", "model_config", "admission_tier"})
    for key in sorted(overrides):
        val = overrides[key]
        if "." in key:
            section, field_name = key.split(".", 1)
            if section not in SECTION_VALID_KEYS:
                raise unknown_field_error(key, ALL_DOTTED_KEYS, offending_value=val)
            validate_allowed_keys({field_name: val}, SECTION_VALID_KEYS[section], section=section)
            spec = _apply_single(spec, section, field_name, val)
            resolved.append(ResolvedFieldEntry(field_path=key, value=str(val), source="explicit_caller"))
        elif key in SECTION_VALID_KEYS:
            try:
                section_map = normalize_json_object(project_json(val), path=key)
            except (ModelingError, ValueError) as exc:
                raise invalid_value_error(
                    key, val, reason=f"Section override {key!r} must be a mapping.",
                    suggested_fix=f"Pass a dict of canonical {key} fields.",
                ) from exc
            validate_allowed_keys(section_map, SECTION_VALID_KEYS[key], section=key)
            for field_name in sorted(section_map):
                field_val = section_map[field_name]
                spec = _apply_single(spec, key, field_name, field_val)
                resolved.append(
                    ResolvedFieldEntry(field_path=f"{key}.{field_name}", value=str(field_val), source="explicit_caller")
                )
        elif key == "model":
            match val:
                case InlineModelConfig():
                    spec = spec.with_model(val)
                case Mapping():
                    spec = spec.with_model(as_str_map(val, "model"))
                case _:
                    spec = spec.with_model(str(val))
            resolved.append(ResolvedFieldEntry(field_path="model", value=spec.model, source="explicit_caller"))
        elif key == "model_config":
            cfg = val if isinstance(val, InlineModelConfig) else InlineModelConfig.from_mapping(as_str_map(val, "model_config"), path="model_config")
            spec = spec.with_model_config(cfg)
            resolved.append(ResolvedFieldEntry(field_path="model_config", value=cfg.name, source="explicit_caller"))
        elif key == "admission_tier":
            spec = spec.with_admission_tier(_narrow_admission_tier(str(val)))
            resolved.append(ResolvedFieldEntry(field_path="admission_tier", value=str(val), source="explicit_caller"))
        else:
            raise unknown_field_error(key, (*sorted(valid_top), *ALL_DOTTED_KEYS), offending_value=val)
    return spec


def _apply_single(spec: SimulationSpec, section: str, name: str, val: _V) -> SimulationSpec:
    if section == "hardware":
        return _override_hardware(spec, name, val)
    if section == "parallel":
        return _override_parallel(spec, name, val)
    if section == "env":
        return _override_env(spec, name, val)
    if section == "opt":
        return _override_opt(spec, name, val)
    if section == "speculation":
        return _override_speculation(spec, name, val)
    if section == "workload":
        return _override_workload(spec, name, val)
    return _override_expert(spec, name, val)


def _override_hardware(spec: SimulationSpec, name: str, val: _V) -> SimulationSpec:
    path = f"hardware.{name}"
    if name == "sku":
        return spec.with_hardware(sku=str(val))
    if name == "num_devices":
        return spec.with_hardware(num_devices=parse_int_token(val, path))
    if name == "ranks_per_node":
        return spec.with_hardware(ranks_per_node=parse_int_token(val, path))
    if name == "topology_preset":
        return spec.with_hardware(topology_preset=str(val))
    return spec.with_hardware(superpod_size=parse_int_token(val, path))


def _override_parallel(spec: SimulationSpec, name: str, val: _V) -> SimulationSpec:
    path = f"parallel.{name}"
    if name == "tp":
        return spec.with_parallel(tp=parse_int_token(val, path))
    if name == "dp":
        return spec.with_parallel(dp=parse_int_token(val, path))
    if name == "ep":
        return spec.with_parallel(ep=parse_int_token(val, path))
    if name == "pp":
        return spec.with_parallel(pp=parse_int_token(val, path))
    if name == "pcp":
        return spec.with_parallel(pcp=parse_int_token(val, path))
    if name == "dcp":
        return spec.with_parallel(dcp=parse_int_token(val, path))
    if name == "sp":
        return spec.with_parallel(sp=parse_bool_token(val, path))
    if name == "shared_expert_dp":
        return spec.with_parallel(shared_expert_dp=parse_bool_token(val, path))
    if name == "redundant_experts_per_rank":
        return spec.with_parallel(redundant_experts_per_rank=parse_int_token(val, path))
    if name == "pcp_o_proj_weight_sharding":
        return spec.with_parallel(pcp_o_proj_weight_sharding=parse_bool_token(val, path))
    if name == "dcp_q_replicate":
        return spec.with_parallel(dcp_q_replicate=parse_bool_token(val, path))
    if name == "scoped_tp":
        return spec.with_parallel(scoped_tp=_parse_int_mapping(val, path))
    if name == "linear_sharding":
        return spec.with_parallel(linear_sharding=_parse_int_mapping(val, path))
    if name == "pp_layer_partition":
        return spec.with_parallel(pp_layer_partition=_parse_int_tuple(val, path))
    raise invalid_value_error(path, val, reason="Invalid override value type.", suggested_fix=f"Pass typed value for {path}.")


def _override_env(spec: SimulationSpec, name: str, val: _V) -> SimulationSpec:
    path = f"env.{name}"
    if name == "stack":
        return spec.with_env(stack=str(val))
    if name == "stack_pin":
        return spec.with_env(stack_pin=str(val))
    if name == "cann_version":
        return spec.with_env(cann_version=str(val))
    if name == "hccl_op_expansion_mode":
        return spec.with_env(hccl_op_expansion_mode=parse_hccl_mode(str(val), path))
    if name == "hccl_buffsize_mib":
        return spec.with_env(hccl_buffsize_mib=parse_int_token(val, path))
    if name == "hccl_buffsize_ep_mib":
        return spec.with_env(hccl_buffsize_ep_mib=parse_int_token(val, path))
    if name == "hccl_intra_roce_enable":
        return spec.with_env(hccl_intra_roce_enable=parse_bool_token(val, path))
    if name == "hccl_intra_pcie_enable":
        return spec.with_env(hccl_intra_pcie_enable=parse_bool_token(val, path))
    if name == "task_queue_level":
        return spec.with_env(task_queue_level=parse_task_queue_level(val, path))
    if name == "hccl_algorithms":
        return spec.with_env(hccl_algorithms=_parse_str_mapping(val, path))
    if name == "allocator_settings":
        return spec.with_env(allocator_settings=_parse_str_mapping(val, path))
    if name == "provider_evidence":
        return spec.with_env(provider_evidence=_parse_str_mapping(val, path))
    if name == "installed_providers":
        try:
            projected = project_json(val)
        except ValueError as exc:
            raise invalid_value_error(
                path, val, reason=f"Invalid env override value: {exc}", suggested_fix=f"Pass typed value for {path}.",
            ) from exc
        if isinstance(projected, list):
            return spec.with_env(installed_providers=frozenset(str(x) for x in projected))
    raise invalid_value_error(path, val, reason="Invalid env override value.", suggested_fix=f"Pass typed value for {path}.")


def _override_opt(spec: SimulationSpec, name: str, val: _V) -> SimulationSpec:
    path = f"opt.{name}"
    if name == "quant":
        match val:
            case QuantSpec():
                return spec.with_opt(quant=val)
            case Mapping():
                return spec.with_opt(quant=coerce_quant_spec(as_str_map(val, path), path))
            case _:
                return spec.with_opt(quant=str(val))
    if name == "quant_spec":
        qspec = val if isinstance(val, QuantSpec) else coerce_quant_spec(as_str_map(val, path), path)
        return spec.with_opt(quant_spec=qspec)
    if name == "kv_cache_dtype":
        return spec.with_opt(kv_cache_dtype=str(val))
    if name == "indexer_kv_dtype":
        return spec.with_opt(indexer_kv_dtype=str(val))
    if name == "graph_capture":
        return spec.with_opt(graph_capture=parse_graph_mode(str(val), path))
    if name == "cudagraph_capture_sizes":
        return spec.with_opt(cudagraph_capture_sizes=_parse_int_tuple(val, path))
    if name == "torch_compile":
        return spec.with_opt(torch_compile=parse_bool_token(val, path))
    if name == "npugraph_ex":
        return spec.with_opt(npugraph_ex=parse_bool_token(val, path))
    if name == "enable_super_kernel":
        return spec.with_opt(enable_super_kernel=parse_bool_token(val, path))
    if name == "flashcomm1":
        return spec.with_opt(flashcomm1=parse_bool_token(val, path))
    if name == "fused_mc2":
        return spec.with_opt(fused_mc2=parse_int_token(val, path))
    if name == "prefill_mc2":
        return spec.with_opt(prefill_mc2=parse_bool_token(val, path))
    if name == "force_eplb":
        return spec.with_opt(force_eplb=parse_bool_token(val, path))
    if name == "mlapo":
        return spec.with_opt(mlapo=parse_bool_token(val, path))
    if name == "multistream_shared_expert":
        return spec.with_opt(multistream_shared_expert=parse_bool_token(val, path))
    if name == "mix_placement":
        return spec.with_opt(mix_placement=parse_bool_token(val, path))
    if name == "sfa_dcp_sharded_indexer":
        return spec.with_opt(sfa_dcp_sharded_indexer=parse_bool_token(val, path))
    if name == "moe_comm_mode":
        return spec.with_opt(moe_comm_mode=parse_moe_comm(str(val), path))
    if name == "engram_cpu_offload":
        return spec.with_opt(engram_cpu_offload=parse_bool_token(val, path))
    if name == "sparse_kv_offload":
        return spec.with_opt(sparse_kv_offload=parse_bool_token(val, path))
    if name == "feature_track":
        return spec.with_opt(feature_track=parse_feature_track(str(val), path))
    raise invalid_value_error(path, val, reason="Invalid opt override value.", suggested_fix=f"Pass typed value for {path}.")


def _override_speculation(spec: SimulationSpec, name: str, val: _V) -> SimulationSpec:
    path = f"speculation.{name}"
    if name == "method":
        return spec.with_speculation(method=parse_spec_method(str(val), path))
    if name == "draft_model":
        return spec.with_speculation(draft_model=str(val))
    if name == "proposal_tokens":
        return spec.with_speculation(proposal_tokens=parse_int_token(val, path))
    if name == "acceptance_length":
        return spec.with_speculation(acceptance_length=parse_float_token(val, path))
    if name == "observed_acceptance_length":
        return spec.with_speculation(observed_acceptance_length=parse_float_token(val, path))
    if name == "draft_max_model_len":
        return spec.with_speculation(draft_max_model_len=parse_int_token(val, path))
    if name == "draft_enforce_eager":
        return spec.with_speculation(draft_enforce_eager=parse_bool_token(val, path))
    if name == "recover_ssm":
        return spec.with_speculation(recover_ssm=parse_bool_token(val, path))
    return spec.with_speculation(allow_synthetic_gqa_draft=parse_bool_token(val, path))


def _override_workload(spec: SimulationSpec, name: str, val: _V) -> SimulationSpec:
    path = f"workload.{name}"
    if name == "prompt_tokens":
        return spec.with_workload(prompt_tokens=parse_int_token(val, path))
    if name == "output_tokens":
        return spec.with_workload(output_tokens=parse_int_token(val, path))
    if name == "concurrency":
        return spec.with_workload(concurrency=parse_int_token(val, path))
    if name == "prefix_tokens":
        return spec.with_workload(prefix_tokens=parse_int_token(val, path))
    if name == "arrival_gap_ms":
        return spec.with_workload(arrival_gap_ms=parse_float_token(val, path))
    if name == "block_size":
        return spec.with_workload(block_size=parse_int_token(val, path))
    if name == "max_model_len":
        return spec.with_workload(max_model_len=parse_int_token(val, path))
    if name == "max_num_seqs":
        return spec.with_workload(max_num_seqs=parse_int_token(val, path))
    if name == "max_num_batched_tokens":
        return spec.with_workload(max_num_batched_tokens=parse_int_token(val, path))
    if name == "chunked_prefill":
        return spec.with_workload(chunked_prefill=parse_bool_token(val, path))
    if name == "async_scheduling":
        return spec.with_workload(async_scheduling=parse_bool_token(val, path))
    if name == "role":
        return spec.with_workload(role=parse_role(str(val), path))
    if name == "ttft_slo_ms":
        return spec.with_workload(ttft_slo_ms=parse_float_token(val, path))
    if name == "tpot_slo_ms":
        return spec.with_workload(tpot_slo_ms=parse_float_token(val, path))
    if name == "pd_kv_transfer":
        return spec.with_workload(pd_kv_transfer=str(val))
    if name == "moe_routing_assumption":
        return spec.with_workload(moe_routing_assumption=parse_moe_routing_assumption(str(val), path))
    if name == "moe_routing_phase":
        return spec.with_workload(moe_routing_phase=parse_int_token(val, path))
    return spec.with_workload(prefix_cache=parse_bool_token(val, path))


def _override_expert(spec: SimulationSpec, name: str, val: _V) -> SimulationSpec:
    path = f"expert.{name}"
    if name == "layers":
        return spec.with_expert(layers=parse_int_token(val, path))
    if name == "n_routed_experts":
        return spec.with_expert(n_routed_experts=parse_int_token(val, path))
    if name == "num_experts_per_tok":
        return spec.with_expert(num_experts_per_tok=parse_int_token(val, path))
    if name == "promote_dense_to_moe":
        return spec.with_expert(promote_dense_to_moe=parse_bool_token(val, path))
    if name == "language_model_only":
        return spec.with_expert(language_model_only=parse_bool_token(val, path))
    if name == "collective_startup_mode":
        return spec.with_expert(collective_startup_mode=parse_collective_startup_mode(str(val), path))
    if name == "matrix_compute_policy":
        return spec.with_expert(matrix_compute_policy=parse_matrix_compute_policy(str(val), path))
    if name == "hardware_derivation":
        return spec.with_expert(hardware_derivation=_parse_str_mapping(val, path))
    if name == "fabric_overrides":
        return spec.with_expert(fabric_overrides=_parse_float_mapping(val, path))
    if name == "diffusion_options":
        return spec.with_expert(diffusion_options=_parse_str_mapping(val, path))
    raise invalid_value_error(path, val, reason="Invalid expert override.", suggested_fix=f"Use with_expert({name}=...).")
