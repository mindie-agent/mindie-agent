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
from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Protocol, TypeGuard, TypeVar

from mindie_agent.core.memo_scope import IdentityKey, _bounded_lru_cache
from mindie_agent.sim.backends import parse_hardware
from mindie_agent.sim.backends.abi_registry import ProbedAbiRegistry, default_abi_registry
from mindie_agent.sim.catalog.context_parallel import validate_parallel
from mindie_agent.sim.catalog.serialization import parse_model_spec
from mindie_agent.sim.compose.case import decode_case
from mindie_agent.sim.ir.feature_plan import ArchFamilyCode
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonValue, Slot
from mindie_agent.sim.model_catalog import normalize_model
from mindie_agent.sim.schema.case import (
    Case,
    RequestMediaTokensEntry,
    RuntimeShardingOverrides,
    Software,
)
from mindie_agent.sim.schema.common import ModelingError, _unknown, validate_expert_partition
from mindie_agent.sim.schema.hardware import Hardware
from mindie_agent.sim.schema.model import ModelSpec, SloSpec, WorkloadSpec

if TYPE_CHECKING:
    from mindie_agent.sim.schema.json_wire import JsonObject

    from .frontend.sparse_offload_memory import _SparseOffloadSelection

_PARSE_MEMO_LIMIT = 8


def normalize_case(value: Case) -> Case:
    """Normalize a frozen case and reuse the result for the same declaration."""
    if not isinstance(value, Case):
        raise ModelingError("case_normalization_requires_frozen_case")
    return _normalize_case_cached(IdentityKey(value), default_abi_registry())


@_bounded_lru_cache(maxsize=_PARSE_MEMO_LIMIT)
def _normalize_case_cached(value: IdentityKey[Case], registry: ProbedAbiRegistry) -> Case:
    return _parse_case_uncached(value.value, registry)


_Value = TypeVar("_Value")


def _parse_case_uncached(value: Case | Mapping[str, _Value], registry: ProbedAbiRegistry) -> Case:
    return _normalize_parsed_case(decode_case(value), registry)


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
    """Parse a pure-model declaration without fabricating a workload.

    ``model`` + ``runtime`` + ``machine``/``hardware`` are sufficient.  The
    returned Case carries an empty WorkloadSpec; callers pass explicit
    RequestView geometry to the forward/assembly entry.  A complete Case still
    parses through :func:`parse_case`.
    """
    if isinstance(value, Case):
        case = value
        if not _is_hardware(case.machine):
            case = Case(parse_hardware(case.machine.to_dict()), case.model,
                        case.workload, Software.from_mapping(case.runtime.to_dict()),
                        case.slo)
    else:
        _unknown(value, {"machine", "hardware", "model", "runtime", "slo",
                         "schema", "structure_variant"}, "pure_model")
        missing = {"model"} | ({"machine"} if "hardware" not in value else set())
        missing = {key for key in missing if key not in value}
        if missing:
            raise ModelingError("pure_model_missing_fields:" + ",".join(sorted(missing)))
        if value.get("structure_variant"):
            raise ModelingError("structure_variant_retired:use_model_layer_plans_or_layer_overrides")
        machine = value.get("machine", value.get("hardware"))
        case = Case(
            machine=parse_hardware(_json_record(machine)),
            model=parse_model_spec(value["model"]),
            workload=WorkloadSpec._pure_model_sentinel(),
            runtime=Software.from_mapping(_json_record(value.get("runtime", {}))),
            slo=SloSpec.from_mapping(value.get("slo", JsonNull.NULL)),
        )
    return _normalize_parsed_case(replace(case, workload=WorkloadSpec._pure_model_sentinel()), default_abi_registry())


class _PrepareSparseOffload(Protocol):
    def __call__(
        self, model: ModelSpec, runtime: Software, machine: Hardware, workload: WorkloadSpec,
        binding: _SparseOffloadSelection, /, *, shipping_available: Callable[[str, str], bool],
    ) -> tuple[ModelSpec, Software]: ...


def _prepare_lowered_case(
    model: ModelSpec, runtime: Software, case: Case, registry: ProbedAbiRegistry,
    lowerings: Mapping[str, JsonValue],
) -> tuple[ModelSpec, Software]:
    from .frontend.software_bindings import select
    from .implementation_selection import prepared_selection

    pool = prepared_selection(lowerings, "pool_key_indexer")
    if pool and pool.name == "ascend_cann_keypool_caller":
        model = pool.module.prepare_model(model, runtime, pool)
    elif model.cache_policy.native_keypool_caller.present:
        model = replace(model, cache_policy=replace(model.cache_policy, native_keypool_caller=EMPTY_SLOT))
    prolog = prepared_selection(lowerings, "mla_prolog")
    if prolog:
        model = prolog.module.prepare_model(model, runtime, prolog)
    head_padding = prepared_selection(lowerings, "mla_head_padding")
    if head_padding:
        model = head_padding.module.prepare_model(model, runtime)
    elif model.cache_policy.mla_head_padding.present:
        # Parsed cases can be reused with another explicit implementation.
        # Derived prepared-weight/head state must not survive its selection.
        model = replace(model, cache_policy=replace(model.cache_policy, mla_head_padding=EMPTY_SLOT))
    conv = prepared_selection(lowerings, "causal_conv_update")
    if conv:
        from .frontend.causal_conv_builders import prepare_model as prepare_convolution_model

        model = prepare_convolution_model(model, runtime)
    elif model.lowering_hints.causal_conv_update.present:
        model = replace(model, lowering_hints=replace(model.lowering_hints, causal_conv_update=EMPTY_SLOT))
    kda_projection = select(lowerings, "kda_input_projection")
    if kda_projection:
        model = kda_projection.module.prepare_model(model, runtime)
    elif model.lowering_hints.kda_input_projection.present:
        model = replace(model, lowering_hints=replace(model.lowering_hints, kda_input_projection=EMPTY_SLOT))
    mx_matrix = prepared_selection(lowerings, "mx_matrix")
    if mx_matrix:
        model = mx_matrix.module.prepare_model(model, runtime, mx_matrix)
    elif model.lowering_hints.prepared_mx32_matrix.present:
        model = replace(model, lowering_hints=replace(model.lowering_hints, prepared_mx32_matrix=EMPTY_SLOT))
    sparse_offload = select(lowerings, "sparse_kv_offload")
    if sparse_offload:
        from .frontend.sparse_offload_memory import prepare_case

        prepare_sparse_offload: _PrepareSparseOffload = prepare_case
        return prepare_sparse_offload(
            model, runtime, case.machine, case.workload, sparse_offload,
            shipping_available=registry.is_shipping_available)
    if (
        model.cache_policy.sparse_kv_offload
        or runtime.execution_overrides.sparse_kv_offload
        or runtime.execution_overrides.sparse_kv_offload_budget.present
    ):
        from mindie_agent.sim.prediction.frontend.sparse_offload_memory import (
            strip_case,
        )
        model, runtime = strip_case(model, runtime)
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
    from .frontend.attnres_builders import NATIVE_KIND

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
            and registry.is_shipping_available(NATIVE_KIND, arch_text)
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
