# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Structural input normalization for the mechanism simulator.

[Role] Turn catalog or explicit geometry into the same layer and quant records.
[Invariants] A catalog supplies structure, never latency. Layer count and
  dimensions are calculation inputs. Measured pools and serving floors do not
  participate in admission or in model normalization.
[Timeouts & Locks] Metadata-only parsing; no weights or device contexts.
[Side-Effect Policy] Creates immutable records without modifying caller inputs.
"""
from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Literal, TypeAlias, TypeGuard, TypeVar

from mindie_agent.core.memo_scope import IdentityKey, _bounded_lru_cache
from mindie_agent.sim.backends import parse_hardware
from mindie_agent.sim.backends.abi_registry import ProbedAbiRegistry, default_abi_registry
from mindie_agent.sim.catalog.context_parallel import validate_parallel
from mindie_agent.sim.catalog.loading import load_model
from mindie_agent.sim.catalog.serialization import parse_model_spec
from mindie_agent.sim.ir.feature_plan import (
    ArchFamilyCode,
    CapturedExecutionMode,
    ResolvedMoeComm,
    RuntimeOptimizationMode,
    StageEAdmissionModeKind,
    StageEProvenanceTierKind,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonObject, JsonValue, Slot
from mindie_agent.sim.model_catalog import normalize_model
from mindie_agent.sim.schema.common import ModelingError, validate_expert_partition
from mindie_agent.sim.schema.hardware import Hardware
from mindie_agent.sim.schema.json_wire import JsonTree, normalize_json_object
from mindie_agent.sim.schema.model import ModelSpec, SloSpec, WorkloadSpec
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.runtime_contracts import (
    Case,
    RequestMediaTokensEntry,
    RuntimeAdmissionPolicy,
    RuntimeShardingOverrides,
    RuntimeStackContext,
    Software,
)

if TYPE_CHECKING:
    from mindie_agent.sim.schema.json_wire import JsonObject

_ATTNRES_NATIVE_KIND = "AttnResFwd"
_PARSE_MEMO_LIMIT = 8
_MC2_FUSED_LEVELS: tuple[Literal[0, 1, 2, 3], ...] = (0, 1, 2, 3)
_DEFAULT_SOFTWARE = Software()


def normalize_case(value: Case) -> Case:
    """Normalize a frozen case and reuse the result for the same declaration."""
    if not isinstance(value, Case):
        raise ModelingError("case_normalization_requires_frozen_case")
    return _normalize_case_cached(IdentityKey(value), default_abi_registry())


@_bounded_lru_cache(maxsize=_PARSE_MEMO_LIMIT)
def _normalize_case_cached(value: IdentityKey[Case], registry: ProbedAbiRegistry) -> Case:
    return _parse_case_uncached(value.value, registry)


_Value = TypeVar("_Value")
_WireMapValue: TypeAlias = (
    JsonTree
    | Hardware
    | ModelSpec
    | WorkloadSpec
    | Software
    | SloSpec
    | ParallelSpec
    | RuntimeStackContext
    | RuntimeAdmissionPolicy
)


def _is_wire_mapping(value: _Value) -> TypeGuard[Mapping[str, _WireMapValue]]:
    return isinstance(value, Mapping)


def _is_wire_seq(value: _Value) -> TypeGuard[list[_WireMapValue] | tuple[_WireMapValue, ...]]:
    return isinstance(value, (list, tuple))


def _is_wire_pair(value: _Value) -> TypeGuard[list[_WireMapValue] | tuple[_WireMapValue, ...]]:
    return isinstance(value, (list, tuple)) and len(value) == 2


_PARALLEL_RUNTIME_KEYS = frozenset({
    "dp", "tp", "ep", "pp", "cp", "pcp", "dcp", "etp", "external_dp",
    "rank_table", "linear_sharding", "scoped_tp", "cp_spans_dp",
    "ep_dp_width", "dcp_dp_width", "tp_override",
})


def _is_present_wire(value: _Value) -> bool:
    return value is not None and value is not JsonNull.NULL and value != EMPTY_SLOT


def _as_int_wire(value: _Value) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ModelingError(f"runtime_int_invalid:{value!r}")
    return int(value)


def _as_float_wire(value: _Value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ModelingError(f"runtime_float_invalid:{value!r}")
    return float(value)


def _as_int_tuple(value: _Value) -> tuple[int, ...]:
    if not _is_wire_seq(value):
        return ()
    return tuple(_as_int_wire(item) for item in value)


def _decode_software_mapping(raw: Mapping[str, _Value]) -> Software:
    par_raw = raw.get("parallel")
    parallel: ParallelSpec
    if isinstance(par_raw, ParallelSpec):
        parallel = par_raw
    else:
        par_map: dict[str, JsonValue] = (
            normalize_json_object(par_raw) if _is_wire_mapping(par_raw) else {}
        )
        for key in _PARALLEL_RUNTIME_KEYS:
            if key in raw and key not in par_map and _is_present_wire(raw[key]):
                par_map[key] = normalize_json_object({"v": raw[key]})["v"]
        parallel = ParallelSpec.from_mapping(par_map) if par_map else ParallelSpec()
    max_input = (
        Slot.of(_as_int_wire(raw["max_num_input_tokens"]))
        if "max_num_input_tokens" in raw and _is_present_wire(raw["max_num_input_tokens"])
        else EMPTY_SLOT
    )
    raw_pp = raw.get("pp_layer_partition")
    pp_part: Slot[tuple[int, ...]] = (
        Slot.of(_as_int_tuple(raw_pp)) if _is_wire_seq(raw_pp) else EMPTY_SLOT
    )
    raw_split = raw.get("splitting_ops")
    split_ops: Slot[tuple[str, ...]] = (
        Slot.of(tuple(str(x) for x in raw_split)) if _is_wire_seq(raw_split) else EMPTY_SLOT
    )
    mtp_acc: Slot[float] = (
        Slot.of(_as_float_wire(raw["mtp_acceptance_length"]))
        if "mtp_acceptance_length" in raw and _is_present_wire(raw["mtp_acceptance_length"])
        else Slot.of(1.0)
    )
    raw_sc = raw.get("stack_context")
    stack_context = raw_sc if isinstance(raw_sc, RuntimeStackContext) else RuntimeStackContext()
    if _is_wire_mapping(raw_sc):
        fields_sc = raw_sc.get("fields")
        sc_map: Mapping[str, _WireMapValue] = (
            {str(item[0]): item[1] for item in fields_sc if _is_wire_pair(item)}
            if isinstance(fields_sc, list) and _is_wire_seq(fields_sc)
            else raw_sc
        )
        cap_raw = str(sc_map.get("captured_execution_mode") or "")
        cap_lit: CapturedExecutionMode = (
            "NONE" if cap_raw == "NONE"
            else "PIECEWISE" if cap_raw == "PIECEWISE"
            else "FULL" if cap_raw == "FULL"
            else "DECODE_ONLY_GRAPH_CAPTURE" if cap_raw == "DECODE_ONLY_GRAPH_CAPTURE"
            else "FULL_AND_PIECEWISE" if cap_raw == "FULL_AND_PIECEWISE" else ""
        )
        opt_raw = str(sc_map.get("optimization_mode") or "")
        opt_lit: RuntimeOptimizationMode = (
            "simulation" if opt_raw == "simulation" else "modeling" if opt_raw == "modeling" else ""
        )
        mr2 = sc_map.get("model_runner_v2")
        stack_context = RuntimeStackContext(
            stack_id=str(sc_map.get("stack_id") or ""),
            feature_track=str(sc_map.get("feature_track") or ""),
            stack_track=str(sc_map.get("stack_track") or ""),
            deployment_role=str(sc_map.get("deployment_role") or ""),
            target_arch=str(sc_map.get("target_arch") or ""),
            hardware_sku=str(sc_map.get("hardware_sku") or ""),
            raw_eager=bool(sc_map["raw_eager"]) if "raw_eager" in sc_map else False,
            captured_execution_mode=cap_lit,
            model_runner_v2=Slot.of(mr2) if isinstance(mr2, bool) else EMPTY_SLOT,
            optimization_mode=opt_lit,
        )
    raw_adm = raw.get("admission")
    admission = raw_adm if isinstance(raw_adm, RuntimeAdmissionPolicy) else RuntimeAdmissionPolicy()
    if _is_wire_mapping(raw_adm):
        fields_adm = raw_adm.get("fields")
        adm_map: Mapping[str, _WireMapValue] = (
            {str(item[0]): item[1] for item in fields_adm if _is_wire_pair(item)}
            if isinstance(fields_adm, list) and _is_wire_seq(fields_adm)
            else raw_adm
        )
        mode_raw = str(adm_map.get("stage_e_admission_mode") or "")
        mode_lit: StageEAdmissionModeKind = (
            "certified_shipping" if mode_raw == "certified_shipping"
            else "uncertified_structural_probe" if mode_raw == "uncertified_structural_probe"
            else "DIAGNOSTIC_UNSEALED" if mode_raw.upper() == "DIAGNOSTIC_UNSEALED" else ""
        )
        tier_raw = str(adm_map.get("provenance_tier") or "")
        tier_lit: StageEProvenanceTierKind = (
            "SEALED_SIMULATION" if tier_raw == "SEALED_SIMULATION"
            else "UNCERTIFIED_STRUCTURAL_PROBE" if tier_raw == "UNCERTIFIED_STRUCTURAL_PROBE"
            else "LEGACY_A2_ARCHIVED" if tier_raw == "LEGACY_A2_ARCHIVED"
            else "THEORETICAL_UPPER_BOUND" if tier_raw == "THEORETICAL_UPPER_BOUND"
            else "DIAGNOSTIC_UNSEALED" if tier_raw == "DIAGNOSTIC_UNSEALED" else ""
        )
        admission = RuntimeAdmissionPolicy(
            stage_e_admission_mode=mode_lit,
            provenance_tier=tier_lit,
            production_prediction=bool(adm_map["production_prediction"]) if "production_prediction" in adm_map else True,
            diagnostic_mode=bool(adm_map["diagnostic_mode"]) if "diagnostic_mode" in adm_map else False,
            model_checkpoint_fingerprint=str(adm_map.get("model_checkpoint_fingerprint") or ""),
            effective_quant_class=str(adm_map.get("effective_quant_class") or ""),
        )
    raw_mc2 = raw.get("resolved_moe_comm")
    resolved_mc2: Slot[ResolvedMoeComm] = EMPTY_SLOT
    if _is_wire_mapping(raw_mc2) and "enable_fused_mc2" in raw_mc2:
        lvl_int = _as_int_wire(raw_mc2["enable_fused_mc2"])
        lvl: Literal[0, 1, 2, 3] = _MC2_FUSED_LEVELS[lvl_int] if 0 <= lvl_int < len(_MC2_FUSED_LEVELS) else 0
        resolved_mc2 = Slot.of(
            ResolvedMoeComm(lvl, bool(raw_mc2["mega_moe_supported"]) if "mega_moe_supported" in raw_mc2 else False),
        )
    raw_lp = raw.get("lowering_passes")
    lowering_passes = tuple(str(x) for x in raw_lp) if _is_wire_seq(raw_lp) else ("activation_quantization",)
    def _int_opt(k: str, default: int) -> int:
        return _as_int_wire(raw[k]) if k in raw and _is_present_wire(raw[k]) else default
    def _bool_opt(k: str, default: bool) -> bool:
        return bool(raw[k]) if k in raw and _is_present_wire(raw[k]) else default
    def _str_opt(k: str, default: str) -> str:
        return str(raw[k]) if k in raw and _is_present_wire(raw[k]) else default
    def _map_opt(k: str) -> JsonObject:
        v = raw.get(k)
        return normalize_json_object(v) if _is_wire_mapping(v) else {}
    return Software(
        max_num_batched_tokens=_int_opt("max_num_batched_tokens", _DEFAULT_SOFTWARE.max_num_batched_tokens),
        max_num_seqs=_int_opt("max_num_seqs", _DEFAULT_SOFTWARE.max_num_seqs),
        max_model_len=_int_opt("max_model_len", _DEFAULT_SOFTWARE.max_model_len),
        max_num_input_tokens=max_input,
        enable_chunked_prefill=_bool_opt("enable_chunked_prefill", True),
        kv_block_size=_int_opt("kv_block_size", _DEFAULT_SOFTWARE.kv_block_size),
        gpu_memory_utilization=_as_float_wire(raw["gpu_memory_utilization"]) if "gpu_memory_utilization" in raw and _is_present_wire(raw["gpu_memory_utilization"]) else _DEFAULT_SOFTWARE.gpu_memory_utilization,
        parallel=parallel,
        pp_layer_partition=pp_part,
        pp_microbatches=_int_opt("pp_microbatches", 1),
        async_scheduling=_bool_opt("async_scheduling", False),
        graph_mode=_str_opt("graph_mode", "auto"),
        graph_capture_mode=_str_opt("graph_capture_mode", "full"),
        enable_torch_compile=_bool_opt("enable_torch_compile", True),
        enable_npugraph_ex=_bool_opt("enable_npugraph_ex", True),
        graph_buckets=_as_int_tuple(raw.get("graph_buckets")),
        graph_capture_keys=_as_int_tuple(raw.get("graph_capture_keys")),
        piecewise_capture_keys=_as_int_tuple(raw.get("piecewise_capture_keys")),
        decode_cudagraph_capture_request_sizes=_as_int_tuple(raw.get("decode_cudagraph_capture_request_sizes")),
        mixed_mode=_str_opt("mixed_mode", "none"),
        splitting_ops=split_ops,
        invalid_full_modes=_bool_opt("invalid_full_modes", False),
        ep_alltoall_high_throughput=_bool_opt("ep_alltoall_high_throughput", False),
        multistream_overlap_shared_expert=_bool_opt("multistream_overlap_shared_expert", False),
        moe_recipe=_str_opt("moe_recipe", "alltoall"),
        mc2_chunks=_int_opt("mc2_chunks", _DEFAULT_SOFTWARE.mc2_chunks),
        mtp_acceptance_length=mtp_acc,
        recover_ssm=_bool_opt("recover_ssm", False),
        engram_cpu_offload=_bool_opt("engram_cpu_offload", False),
        stack_impl=_str_opt("stack_impl", ""),
        stack_version=_str_opt("stack_version", ""),
        kernel_format=_str_opt("kernel_format", ""),
        kernels=_map_opt("kernels"),
        submission=_map_opt("submission"),
        serving_io=_map_opt("serving_io"),
        attention_policy=_map_opt("attention_policy"),
        routing=_map_opt("routing"),
        tensor_layouts=_map_opt("tensor_layouts"),
        final_norm_scope=_str_opt("final_norm_scope", "all"),
        lowering_passes=lowering_passes,
        memory=_map_opt("memory"),
        collective_startup_mode=_str_opt("collective_startup_mode", "legacy"),
        matrix_compute_policy=_str_opt("matrix_compute_policy", "auto"),
        prefix_cache_mode=_str_opt("prefix_cache_mode", "private"),
        prefix_read_mode=_str_opt("prefix_read_mode", "auto"),
        homogeneous_graph_reuse=_str_opt("homogeneous_graph_reuse", "off"),
        kv_block_size_defaulted=not ("kv_block_size" in raw and _is_present_wire(raw["kv_block_size"])),
        resolved_moe_comm=resolved_mc2,
        stack_context=stack_context,
        admission=admission,
    )


def _decode_case_mapping(raw: Mapping[str, _Value], *, pure_model: bool = False) -> Case:
    if "machine" not in raw or "model" not in raw:
        raise ModelingError("case_decoding_requires_typed_case")
    raw_machine = raw["machine"]
    machine = raw_machine if isinstance(raw_machine, Hardware) else (
        parse_hardware(normalize_json_object(raw_machine))
        if _is_wire_mapping(raw_machine) else None
    )
    if machine is None:
        raise ModelingError("case_decoding_requires_typed_case")
    raw_model = raw["model"]
    model: ModelSpec
    if isinstance(raw_model, ModelSpec):
        model = raw_model
    elif isinstance(raw_model, str):
        model = load_model(raw_model)
    elif _is_wire_mapping(raw_model):
        model = parse_model_spec(normalize_json_object(raw_model))
    else:
        raise ModelingError("case_decoding_requires_typed_case")
    workload: WorkloadSpec
    if pure_model:
        workload = WorkloadSpec._pure_model_sentinel()
    else:
        raw_wl = raw.get("workload")
        if isinstance(raw_wl, WorkloadSpec):
            workload = raw_wl
        elif _is_wire_mapping(raw_wl):
            workload = WorkloadSpec.from_mapping(normalize_json_object(raw_wl))
        elif not _is_present_wire(raw_wl):
            workload = WorkloadSpec(())
        else:
            raise ModelingError("case_decoding_requires_typed_case")
    raw_rt = raw.get("runtime")
    runtime: Software
    if isinstance(raw_rt, Software):
        runtime = raw_rt
    elif _is_wire_mapping(raw_rt):
        runtime = _decode_software_mapping(raw_rt)
    elif not _is_present_wire(raw_rt):
        runtime = Software()
    else:
        raise ModelingError("case_decoding_requires_typed_case")
    raw_slo = raw.get("slo")
    slo: SloSpec
    if isinstance(raw_slo, SloSpec):
        slo = raw_slo
    elif _is_wire_mapping(raw_slo):
        slo = SloSpec.from_mapping(normalize_json_object(raw_slo))
    elif not _is_present_wire(raw_slo):
        slo = SloSpec()
    else:
        raise ModelingError("case_decoding_requires_typed_case")
    return Case(machine=machine, model=model, workload=workload, runtime=runtime, slo=slo)


def _parse_case_uncached(value: Case | Mapping[str, _Value], registry: ProbedAbiRegistry) -> Case:
    if isinstance(value, Mapping):
        return _normalize_parsed_case(_decode_case_mapping(value), registry)
    if not isinstance(value, Case):
        raise ModelingError("case_decoding_requires_typed_case")
    return _normalize_parsed_case(value, registry)


def _bind_node_relay_geometry(
    kernels: JsonObject, sharding: RuntimeShardingOverrides, ranks_per_node: int,
) -> RuntimeShardingOverrides:
    """Supply the node geometry required by the ep_alltoall transport declaration."""
    options = kernels.get("moe_transport")
    options = options if isinstance(options, dict) else {}
    if (
        (options.get("mode") == "ep_alltoall" or sharding.enable_ep_alltoall)
        and not options.get("ranks_per_node")
        and not sharding.ep_ranks_per_node
    ):
        return replace(sharding, ep_ranks_per_node=int(ranks_per_node))
    return sharding


def _arch_family_code(arch: str) -> ArchFamilyCode:
    match arch.strip().upper():
        case "A2":
            return "A2"
        case "A3":
            return "A3"
        case "A5":
            return "A5"
        case _:
            return ""


def parse_case(value: Case | Mapping[str, _Value]) -> Case:
    """Parse a declaration into the frozen internal Case.

    A ``Case`` object is frozen and parsing is a pure function of it, so a
    repeated parse of the same declaration object reuses the identical parsed
    value.  A ``Mapping`` declaration may be mutated by its owner and is never
    memoized.
    """
    if isinstance(value, Mapping):
        # A raw mapping is mutable and must never be retained: parsing it is a
        # pure function whose result belongs to the caller's active work only.
        return _parse_case_uncached(value, default_abi_registry())
    return normalize_case(value)


def _is_hardware(value: _Value) -> TypeGuard[Hardware]:
    return isinstance(value, Hardware)


def _is_json_record(value: _Value) -> TypeGuard[Mapping[str, JsonValue]]:
    return isinstance(value, Mapping)


def _json_record(value: JsonValue | None) -> Mapping[str, JsonValue]:
    if _is_json_record(value):
        return value
    raise AttributeError(f"'{type(value).__name__}' object has no attribute 'get'")


def parse_model(value: Case | Mapping[str, JsonValue]) -> Case:
    """Normalize a typed pure-model Case without fabricating a workload."""
    if isinstance(value, Mapping):
        return _normalize_parsed_case(_decode_case_mapping(value, pure_model=True), default_abi_registry())
    if not isinstance(value, Case):
        raise ModelingError("parse_model_requires_typed_case")
    return _normalize_parsed_case(replace(value, workload=WorkloadSpec._pure_model_sentinel()), default_abi_registry())


def _prepare_lowered_case(
    model: ModelSpec, runtime: Software, case: Case, registry: ProbedAbiRegistry,
    lowerings: Mapping[str, JsonValue],
) -> tuple[ModelSpec, Software]:
    from .binding_provenance import select
    from .implementation_selection import prepared_selection

    del case, registry
    if not prepared_selection(lowerings, "pool_key_indexer") and model.cache_policy.native_keypool_caller.present:
        model = replace(model, cache_policy=replace(model.cache_policy, native_keypool_caller=EMPTY_SLOT))
    if not prepared_selection(lowerings, "mla_head_padding") and model.cache_policy.mla_head_padding.present:
        model = replace(model, cache_policy=replace(model.cache_policy, mla_head_padding=EMPTY_SLOT))
    if not prepared_selection(lowerings, "causal_conv_update") and model.lowering_hints.causal_conv_update.present:
        model = replace(model, lowering_hints=replace(model.lowering_hints, causal_conv_update=EMPTY_SLOT))
    if not select(lowerings, "kda_input_projection") and model.lowering_hints.kda_input_projection.present:
        model = replace(model, lowering_hints=replace(model.lowering_hints, kda_input_projection=EMPTY_SLOT))
    if not prepared_selection(lowerings, "mx_matrix") and model.lowering_hints.prepared_mx32_matrix.present:
        model = replace(model, lowering_hints=replace(model.lowering_hints, prepared_mx32_matrix=EMPTY_SLOT))
    if not select(lowerings, "sparse_kv_offload"):
        if model.cache_policy.sparse_kv_offload:
            model = replace(model, cache_policy=replace(model.cache_policy, sparse_kv_offload=False))
        if (
            runtime.execution_overrides.sparse_kv_offload
            or runtime.execution_overrides.sparse_kv_offload_budget.present
        ):
            runtime = replace(
                runtime,
                execution_overrides=replace(
                    runtime.execution_overrides,
                    sparse_kv_offload=False,
                    sparse_kv_offload_budget=EMPTY_SLOT,
                ),
            )
    return model, runtime


def _apply_gdn_assumptions(machine: Hardware, lowerings: Mapping[str, JsonValue]) -> Hardware:
    binding = lowerings.get("gdn_decode")
    options = binding.get("options") if isinstance(binding, dict) else None
    if isinstance(binding, dict):
        assumptions = dict(machine.assumptions)
        assumptions["gdn_decode_selected"] = "1"
        if isinstance(options, dict) and options.get("recurrent_implementation"):
            assumptions["gdn_recurrent_implementation"] = str(options["recurrent_implementation"])
        machine = replace(machine, assumptions=tuple(sorted(assumptions.items())))
    if isinstance(options, dict) and "gating_beta_store" in options:
        store = options.get("gating_beta_store")
        if store in ({}, None):
            store = {"disabled": True}
        elif isinstance(store, dict):
            store = dict(store)
            if not store.get("from_hardware"):
                store.pop("bytes_per_element", None)
        assumptions = dict(machine.assumptions)
        assumptions["gdn_gating_beta_store"] = json.dumps(store, sort_keys=True)
        machine = replace(machine, assumptions=tuple(sorted(assumptions.items())))
    return machine


def _finalize_parsed_runtime(
    case: Case,
    machine: Hardware,
    runtime: Software,
    counts: tuple[int, ...],
    attnres_arch: ArchFamilyCode,
    arch_code: ArchFamilyCode,
) -> Software:
    if case.workload.requests:
        media_pairs = sorted(
            (request.request_id, request.media_tokens)
            for request in case.workload.requests
            if request.media_tokens and not request.media_encoded
        )
        new_media_engram = replace(
            runtime.media_engram,
            request_media_tokens=tuple(
                RequestMediaTokensEntry(request_id=request_id, tokens=tokens)
                for request_id, tokens in media_pairs
            ),
        )
    else:
        new_media_engram = runtime.media_engram
    new_sharding = _bind_node_relay_geometry(
        runtime.kernels, runtime.sharding_overrides, machine.ranks_per_node,
    )
    new_exec = replace(runtime.execution_overrides, attnres_shipping_arch=attnres_arch)
    new_stack_context = (
        replace(runtime.stack_context, target_arch=arch_code)
        if arch_code else runtime.stack_context
    )
    return replace(
        runtime,
        pp_layer_partition=Slot.of(counts),
        stack_context=new_stack_context,
        sharding_overrides=new_sharding,
        execution_overrides=new_exec,
        media_engram=new_media_engram,
    )


def _normalize_parsed_case(case: Case, registry: ProbedAbiRegistry) -> Case:
    model = normalize_model(case.model)
    # Every declared model acquires its explicit native auxiliary plans here,
    # once, before geometry, residency or execution can consume them.  Adapters
    # that already declared plans keep them; an undeclared auxiliary still
    # raises ``draft_explicit_layer_plans_required`` at the geometry entry.
    from mindie_agent.sim.catalog.draft import declare_native_auxiliary_plans
    model = declare_native_auxiliary_plans(model)
    lowerings = _json_record(case.runtime.kernels.get("lowerings", {}))
    model, runtime = _prepare_lowered_case(model, case.runtime, case, registry, lowerings)
    for index, layer in enumerate(model.layer_plans):
        if layer.index != index:
            raise ModelingError("layer_indices_must_be_contiguous")
        for owner in (layer.kv_owner_layer_id, layer.index_k_owner_layer_id,
                      layer.topk_owner_layer_id, layer.candidate_source_layer_id):
            if owner > index:
                raise ModelingError(f"layer_owner_must_precede_consumer:{index}:{owner}")
    p = runtime.parallel
    counts = runtime.pp_layer_partition.value_or(()) or tuple(
        model.layers // p.pp + int(stage < model.layers % p.pp) for stage in range(p.pp)
    )
    validate_expert_partition(model, p.ep)
    validate_parallel(p, model, layer_partition=Slot.of(counts))
    stages = tuple(stage for stage, count in enumerate(counts) for _ in range(count))
    if any(layer.attention in {"gqa", "projection_only"}
           and 0 <= layer.kv_owner_layer_id < layer.index
           and stages[layer.kv_owner_layer_id] != stages[layer.index]
           for layer in model.layer_plans):
        gaps = tuple(sorted({
            *model.coverage.unmodeled_features,
            "cross_pp_shared_kv_receive_residency_and_copy_endpoints",
        }))
        degraded = tuple(sorted({
            *model.coverage.degraded_submodules,
            "cross_pp_shared_kv:transport_only_proxy",
        }))
        new_coverage = replace(
            model.coverage,
            status="partial",
            unmodeled_features=gaps,
            degraded_submodules=degraded,
        )
        model = replace(model, coverage=new_coverage)
    case.machine.validate_placement(p)
    if p.linear_sharding.placements:
        from .sharding.local_tp import validate_local_projection_tp
        validate_local_projection_tp(case)
    case.workload.validate_model(model, runtime)
    if model.auxiliary.present and any(
        draft.value.is_synthetic for draft in (model.auxiliary.value.mtp, model.auxiliary.value.dspark)
        if draft.present
    ):
        spine_slot = runtime.spine_contract
        if spine_slot.present and (
            spine_slot.value.requested_options.optimization_mode == "simulation"
            or runtime.stack_context.optimization_mode == "simulation"
            or spine_slot.value.stack_track in {"eager", "shipping", "proposed"}
        ):
            raise ModelingError(
                "simulation_mode_forbids_synthetic_gqa_draft:"
                "actual_deployment_requires_real_speculative_checkpoint"
            )
    arch_text = case.machine.arch_family
    arch_code = _arch_family_code(arch_text)
    attnres_arch: ArchFamilyCode = (
        arch_code
        if (
            arch_code
            and arch_text in registry.archs
            and any(layer.residual_block_size for layer in model.layer_plans)
            and registry.is_shipping_available(_ATTNRES_NATIVE_KIND, arch_text)
        )
        else ""
    )
    qar_slot = runtime.sharding_overrides.quantized_allreduce
    if qar_slot.present and qar_slot.value.enabled:
        qar = qar_slot.value
        qar_cfg: JsonObject = {"enable": True}
        if qar.min_numel.present:
            qar_cfg["min_numel"] = qar.min_numel.value
        from .sharding.context_parallel import validate_quantized_allreduce_runtime

        validate_quantized_allreduce_runtime(
            {"quantized_all_reduce_config": qar_cfg},
            arch=str(case.machine.arch_family or ""),
            tp=int(p.tp),
        )
    final_lowerings = _json_record(runtime.kernels["lowerings"]) if "lowerings" in runtime.kernels else {}
    machine = _apply_gdn_assumptions(case.machine, final_lowerings)
    final_rt = _finalize_parsed_runtime(
        case, machine, runtime, counts, attnres_arch, arch_code,
    )
    return replace(case, machine=machine, model=model, runtime=final_rt)


def stage_map(model: ModelSpec, runtime: Software) -> tuple[int, ...]:
    counts = runtime.pp_layer_partition.value_or(()) or tuple(
        model.layers // runtime.parallel.pp + int(i < model.layers % runtime.parallel.pp)
        for i in range(runtime.parallel.pp)
    )
    return tuple(stage for stage, count in enumerate(counts) for _ in range(count))
