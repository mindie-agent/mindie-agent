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
from collections.abc import Callable, Iterable, Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Protocol, TypeGuard, TypeVar

from mindie_agent.core.memo_scope import IdentityKey, _bounded_lru_cache
from mindie_agent.sim.backends import parse_hardware
from mindie_agent.sim.backends.abi_registry import ProbedAbiRegistry, default_abi_registry
from mindie_agent.sim.catalog.context_parallel import validate_parallel
from mindie_agent.sim.catalog.serialization import parse_model_spec
from mindie_agent.sim.compose.case import decode_case
from mindie_agent.sim.ir.total_values import JsonNull, JsonValue, Slot
from mindie_agent.sim.model_catalog import normalize_model
from mindie_agent.sim.schema.case import Case, Software
from mindie_agent.sim.schema.common import ModelingError, _unknown, validate_expert_partition
from mindie_agent.sim.schema.hardware import Hardware
from mindie_agent.sim.schema.json_wire import normalize_json_object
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
    kernels: JsonObject, fields: JsonObject, ranks_per_node: int,
) -> None:
    """Supply the node geometry required by the ep_alltoall transport declaration."""
    options = kernels.get("moe_transport")
    options = options if isinstance(options, dict) else {}
    if (options.get("mode") == "ep_alltoall" or fields.get("enable_ep_alltoall", False)) and not options.get("ranks_per_node"):
        fields.setdefault("ep_ranks_per_node", int(ranks_per_node))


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


class _ReplaceModelFields(Protocol):
    def __call__(
        self, model: ModelSpec, /, *, metadata: tuple[tuple[str, JsonValue | tuple[str, ...]], ...],
    ) -> ModelSpec: ...


_replace_model_fields: _ReplaceModelFields = replace


def _legacy_labels(value: JsonValue | tuple[str, ...]) -> Iterable[str]:
    if isinstance(value, (str, tuple, dict)):
        return value
    if isinstance(value, list):
        return [label for label in value if isinstance(label, str)]
    raise TypeError(f"'{type(value).__name__}' object is not iterable")


class _PrepareSparseOffload(Protocol):
    def __call__(
        self, model: ModelSpec, runtime: Software, machine: Hardware, workload: WorkloadSpec,
        binding: _SparseOffloadSelection, /, *, shipping_available: Callable[[str, str], bool],
    ) -> tuple[ModelSpec, Software]: ...


def _normalize_parsed_case(case: Case, registry: ProbedAbiRegistry) -> Case:
    from .frontend.attnres_builders import NATIVE_KIND, SHIPPING_ARCH_KEY

    model = normalize_model(case.model)
    # Every declared model acquires its explicit native auxiliary plans here,
    # once, before geometry, residency or execution can consume them.  Adapters
    # that already declared plans keep them; an undeclared auxiliary still
    # raises ``draft_explicit_layer_plans_required`` at the geometry entry.
    from mindie_agent.sim.catalog.draft import declare_native_auxiliary_plans
    model = declare_native_auxiliary_plans(model)
    from .frontend.software_bindings import select
    from .implementation_selection import prepared_selection

    lowerings = _json_record(case.runtime.kernels.get("lowerings", {}))
    pool = prepared_selection(lowerings,
                              "pool_key_indexer")
    if pool and pool.name == "ascend_cann_keypool_caller":
        model = pool.module.prepare_model(model, case.runtime, pool)
    elif any(key == "native_keypool_caller" for key, _ in model.metadata):
        model = replace(model, metadata=tuple((key, value) for key, value in model.metadata
                                             if key != "native_keypool_caller"))
    prolog = prepared_selection(lowerings, "mla_prolog")
    if prolog:
        model = prolog.module.prepare_model(model, case.runtime, prolog)
    head_padding = prepared_selection(lowerings, "mla_head_padding")
    if head_padding:
        model = head_padding.module.prepare_model(model, case.runtime)
    elif any(key == "mla_head_padding" for key, _ in model.metadata):
        # Parsed cases can be reused with another explicit implementation.
        # Derived prepared-weight/head state must not survive its selection.
        model = replace(model, metadata=tuple((key, value) for key, value in model.metadata
                                             if key != "mla_head_padding"))
    conv = prepared_selection(lowerings, "causal_conv_update")
    if conv:
        from .frontend.causal_conv_builders import prepare_model as prepare_convolution_model

        model = prepare_convolution_model(model, case.runtime)
    elif any(key == "causal_conv_update" for key, _ in model.metadata):
        model = replace(model, metadata=tuple((key, value) for key, value in model.metadata
                                             if key != "causal_conv_update"))
    kda_projection = select(lowerings, "kda_input_projection")
    if kda_projection:
        model = kda_projection.module.prepare_model(model, case.runtime)
    elif any(key == "kda_input_projection" for key, _ in model.metadata):
        model = replace(model, metadata=tuple((key, value) for key, value in model.metadata
                                             if key != "kda_input_projection"))
    mx_matrix = prepared_selection(lowerings, "mx_matrix")
    if mx_matrix:
        model = mx_matrix.module.prepare_model(model, case.runtime, mx_matrix)
    elif any(key == "prepared_mx32_matrix" for key, _ in model.metadata):
        model = replace(model, metadata=tuple((key, value) for key, value in model.metadata
                                             if key != "prepared_mx32_matrix"))
    runtime = case.runtime
    sparse_offload = select(lowerings, "sparse_kv_offload")
    if sparse_offload:
        from .frontend.sparse_offload_memory import prepare_case

        prepare_sparse_offload: _PrepareSparseOffload = prepare_case
        model, runtime = prepare_sparse_offload(
            model, runtime, case.machine, case.workload, sparse_offload,
            shipping_available=registry.is_shipping_available)
    elif any(key == "sparse_kv_offload" for key, _ in model.metadata) or any(key == "sparse_kv_offload" for key, _ in runtime.metadata):
        from mindie_agent.sim.prediction.frontend.sparse_offload_memory import (
            strip_case,
        )
        model, runtime = strip_case(model, runtime)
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
        model_fields: dict[str, JsonValue | tuple[str, ...]] = {key: value for key, value in model.metadata}
        gaps = set(_legacy_labels(model_fields.get("unmodeled_features", ())))
        gaps.add("cross_pp_shared_kv_receive_residency_and_copy_endpoints")
        degraded = set(_legacy_labels(model_fields.get("degraded_submodules", ())))
        degraded.add("cross_pp_shared_kv:transport_only_proxy")
        model_fields.update(model_coverage="partial", unmodeled_features=tuple(sorted(gaps)),
                        degraded_submodules=tuple(sorted(degraded)))
        model = _replace_model_fields(model, metadata=tuple(sorted(model_fields.items())))
    case.machine.validate_placement(p)
    if p.linear_sharding.placements:
        from .sharding.local_tp import validate_local_projection_tp
        validate_local_projection_tp(case)
    case.workload.validate_model(model, runtime)
    runtime_fields = {key: value for key, value in runtime.metadata if key != SHIPPING_ARCH_KEY}
    if model.auxiliary.present and any(
        draft.value.is_synthetic for draft in (model.auxiliary.value.mtp, model.auxiliary.value.dspark)
        if draft.present
    ):
        spine = runtime_fields.get("single_spine")
        if isinstance(spine, dict) and (
            spine.get("optimization_mode") == "simulation"
            or spine.get("stack_track") in {"eager", "shipping", "proposed"}
        ):
            raise ModelingError(
                "simulation_mode_forbids_synthetic_gqa_draft:"
                "actual_deployment_requires_real_speculative_checkpoint"
            )
    # Carry the unaltered case machine/model identity with the parsed runtime so
    # every ordinary FeatureConfig/compiled feature record receives it.  This is
    # the deployment identity, not a measured supply or model-label branch.
    from .frontend.features import _identity_metadata
    identity: JsonObject = normalize_json_object(_identity_metadata(case.machine, model))
    runtime_fields.update(identity)
    # The body frontend and recipe planner consume the same resolved SoC capability.
    arch = case.machine.arch_family
    attnres_capability: tuple[tuple[str, JsonValue], ...] = (
        ((SHIPPING_ARCH_KEY, arch),)
        if (arch in registry.archs and any(layer.residual_block_size for layer in model.layer_plans)
            and registry.is_shipping_available(NATIVE_KIND, arch))
        else ()
    )
    from .sharding.context_parallel import validate_quantized_allreduce_runtime
    validate_quantized_allreduce_runtime(
        runtime_fields, arch=str(case.machine.arch_family or ""), tp=int(p.tp),
    )
    if case.workload.requests:
        media: dict[str, JsonValue] = {
            request.request_id: request.media_tokens
            for request in case.workload.requests
            if request.media_tokens and not request.media_encoded
        }
        if media:
            runtime_fields["media_tokens_by_request"] = media
        else:
            runtime_fields.pop("media_tokens_by_request", None)
    _bind_node_relay_geometry(runtime.kernels, runtime_fields, case.machine.ranks_per_node)
    binding = _json_record(runtime.kernels.get("lowerings", {})).get("gdn_decode")
    options = binding.get("options") if isinstance(binding, dict) else None
    if isinstance(binding, dict):
        assumptions = dict(case.machine.assumptions)
        assumptions["gdn_decode_selected"] = "1"
        if isinstance(options, dict) and options.get("recurrent_implementation"):
            assumptions["gdn_recurrent_implementation"] = str(options["recurrent_implementation"])
        case = replace(case, machine=replace(case.machine, assumptions=tuple(sorted(assumptions.items()))))
    if isinstance(options, dict) and "gating_beta_store" in options:
        store = options.get("gating_beta_store")
        if store in ({}, None):
            store = {"disabled": True}
        elif isinstance(store, dict):
            store = dict(store)
            if not store.get("from_hardware"):
                store.pop("bytes_per_element", None)
        assumptions = dict(case.machine.assumptions)
        assumptions["gdn_gating_beta_store"] = json.dumps(store, sort_keys=True)
        case = replace(case, machine=replace(case.machine, assumptions=tuple(sorted(assumptions.items()))))
    return replace(case, model=model, runtime=replace(
        runtime, pp_layer_partition=Slot.of(counts),
        metadata=tuple(sorted((*runtime_fields.items(), *attnres_capability)))))


def stage_map(model: ModelSpec, runtime: Software) -> tuple[int, ...]:
    counts = runtime.pp_layer_partition.value_or(()) or tuple(
        model.layers // runtime.parallel.pp + int(i < model.layers % runtime.parallel.pp)
        for i in range(runtime.parallel.pp)
    )
    return tuple(stage for stage, count in enumerate(counts) for _ in range(count))
