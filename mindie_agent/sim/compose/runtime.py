# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Runtime profile, lowering selection, and compilation spine helpers for ``compose``.

[Role]
  Resolve stack runtime subsets and sequence-parallel eligibility,
  graph capture buckets, orthogonal compilation flags (``graph_capture_mode`` vs
  ``enable_torch_compile`` / ``enable_npugraph_ex``), stateless single-spine
  contract rehydration, and binding-origin stamps.

[Invariants]
  * Capture mode and bucket eligibility come from the selected stack rule.
  * Compiler flags do not select a capture mode.
  * Bindings installed by ``compose_case`` stamp
    ``recipe_binding_origins`` as ``"stack_profile"`` so caller pins stay distinct.
  * Zero process-wide LRU contract caches, zero ``is_a5``-only AttnRes gates,
    zero ``except ModelingError -> analytical_selection_note`` swallows, zero missing-SKU
    defaults, zero AG014 model-name profile lookups.

[Timeouts & Locks]
  Pure in-memory dictionary and metadata resolution; no I/O or locks.

[Side-Effect Policy]
  Returns new dictionaries or mutates only caller-supplied builder dicts in place.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Literal, Protocol, TypeAlias, TypeGuard, TypeVar

from mindie_agent.sim.catalog.draft_spec import canonical_speculative_method
from mindie_agent.sim.catalog.expert_slots import (
    resolve_moe_route_policy as resolve_moe_route_policy,
)
from mindie_agent.sim.catalog.hardware_family import resolve_sku_host_dma_rates
from mindie_agent.sim.feature_mechanisms import normalize_hw_family
from mindie_agent.sim.ir.bindings import CacheDtypeBinding
from mindie_agent.sim.ir.op_execution_contracts import SpSourceKind
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, Slot
from mindie_agent.sim.schema.case import (
    Case,
    SingleSpineContractReceipt,
    SpineFieldOriginEntry,
    SpineRequestedOptions,
)
from mindie_agent.sim.schema.checkpoint import CheckpointQuantMap
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.common import capture_keys as capture_keys
from mindie_agent.sim.schema.json_wire import (
    is_wire_null,
    plain_json_value,
    project_json,
    wire_array,
    wire_integer,
    wire_mapping,
    wire_number,
)
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.model_types import CacheRegionFormatSpec
from mindie_agent.sim.schema.operators import operator_choice
from mindie_agent.sim.schema.parallel import (
    right_padded_sequence_parallel,
    validate_right_padded_sequence_parallel,
)
from mindie_agent.sim.schema.scenario import (
    ConcurrencyLimits,
    DeploymentModeOrigin,
    ReadyStateAssumption,
    ScenarioContract,
    SLAContract,
    validate_deployment_mode,
)
from mindie_agent.sim.schema.stack import (
    CAPTURE_MODE_TO_RUNTIME,
    PD_TRANSFER_MODES,
    PD_TRANSPORT_KINDS,
    STACK_HOOKS,
    WORK_UNIT_KINDS,
    WORKLOAD_DOMAINS,
    PdConnectorProtocol,
    PdReleasePolicy,
    PdTransportPath,
    RuntimeQuantPlan,
    StackDefaultTrack,
    StackLoweringPlan,
    stack_runtime_policy,
)
from mindie_agent.sim.schema.workload import SpeculativeWorkloadPolicy

_CaseValue: TypeAlias = (
    None | JsonNull | bool | int | float | str | Sequence["_CaseValue"] | Mapping[str, "_CaseValue"]
)
_CaseRecord: TypeAlias = dict[str, _CaseValue]

_CaseEntries: TypeAlias = Mapping[str, _CaseValue] | Iterable[tuple[str, _CaseValue]]


class _RuntimeBindings(Protocol):
    @property
    def AUTOMATIC_LOWERINGS_KEY(self) -> str: ...

    @property
    def RECIPE_BINDING_ORIGINS_KEY(self) -> str: ...

    def _arch_key(self, sku: str, /) -> str: ...
    def _declaration_items(self, value: _CaseValue, /) -> Sequence[_CaseValue]: ...
    def _declaration_record(self, value: _CaseValue, label: str, /) -> _CaseRecord: ...
    def is_automatic_lowering(self, metadata: _CaseEntries, selector: str, /) -> bool: ...
    def record_binding_origin(self, metadata: _CaseEntries, section: str, name: str, origin: str, /) -> _CaseRecord: ...


class _RuntimeInputs(Protocol):
    def default_work_unit_for_domain(self, domain: WorkloadDomain, /) -> WorkUnitKind: ...
    def infer_workload_domain(self, model_spec: ModelSpec, /) -> WorkloadDomain: ...
    def synthetic_checkpoint_quant_map(
        self, model_spec: ModelSpec, /, *, canon: str, native_dtype: str,
    ) -> CheckpointQuantMap: ...
    def resolve_hardware_sku(self, hardware: str, /) -> str: ...


class _ComposePeers:
    bindings: _RuntimeBindings
    inputs: _RuntimeInputs
    decode_case: Callable[[Mapping[str, _CaseValue]], Case]


_peers = _ComposePeers()


if TYPE_CHECKING:
    from mindie_agent.sim.ir.total_values import JsonObject, JsonValue
    from mindie_agent.sim.schema.hardware import Hardware
    from mindie_agent.sim.schema.model_types import QuantSpec
    from mindie_agent.sim.schema.parallel import ParallelSpec
    from mindie_agent.sim.schema.stack import (
        CaptureBucketRule,
        RecipeLoweringBinding,
        ResolvedStackOptions,
        RuntimeStackAdapter,
        StackTrack,
        WorkloadDomain,
        WorkUnitKind,
    )
    from mindie_agent.sim.schema.step import StepRequest

PIECEWISE_CAPTURE_BASE_KEYS = (
    1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192,
)
MIN_DEFAULT_MAX_SEQS = 16
PD_DECODE_DEFAULT_MAX_SEQS = 256
TRACKED_KERNEL_SECTIONS = ("families", "recipes", "lowerings", "programs")
_FP4_ACT_FORMATS = frozenset({"fp4", "fp4_e2m1", "mxfp4"})
_NORM_QUANT_FAMILY_CATEGORIES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("gate_up_projection", ("dense_mlp", "shared_expert")),
    ("qkv_projection", ("attn.qkv", "attn")),
    ("latent_projection", ("mla", "mla.q_a", "mla.kv_a")),
    ("index_projection", ("indexer", "indexer.wq")),
    ("router", ("router",)),
)
_VALID_ROLES = frozenset({"colocated", "pd_disaggregated", "pd_prefill", "pd_decode"})
_VALID_SP_SCOPES = frozenset({"body", "draft"})


def _arch_key(sku_or_arch: str) -> str:

    hw = _peers.bindings._arch_key(sku_or_arch)
    if hw not in {"a2", "a3", "a5"}:
        hw = normalize_hw_family(sku_or_arch)
    if hw not in {"a2", "a3", "a5"}:
        raise ModelingError(f"unsupported_hardware_arch:{sku_or_arch!r}")
    return hw


_Label = TypeVar("_Label", bound=str)


def _declared_label(value: JsonValue, allowed: Iterable[_Label], error: str) -> _Label:
    for label in allowed:
        if value == label:
            return label
    raise ModelingError(f"{error}:{value!r}")


def _optional_record(value: JsonValue | None, label: str) -> JsonObject:
    if value is None or is_wire_null(value) or not value:
        return {}
    if isinstance(value, Mapping):
        return dict(wire_mapping(value, label))
    return {str(key): item for key, item in _wire_pairs(value, label)}


def _wire_pairs(value: JsonValue, label: str) -> Iterable[tuple[JsonValue, JsonValue]]:
    for row in wire_array(value, label):
        key, item = wire_array(row, label)
        yield key, item


def _wire_text(value: JsonValue | None) -> str:
    return str(value or "") if value is not None and not is_wire_null(value) else ""


def _encode_checkpoint_for_metadata(checkpoint_map: CheckpointQuantMap) -> JsonObject:
    from mindie_agent.sim.catalog.checkpoint_reader import lookup_curated_checkpoint

    cid = checkpoint_map.checkpoint_id
    digest = checkpoint_map.digest()
    if cid:
        curated = lookup_curated_checkpoint(cid)
        if curated.present and curated.value.digest() == digest:
            return {"ref": cid, "digest": digest}
    return {"payload": checkpoint_map.to_dict(), "digest": digest}


def register_composed_contracts(
    *,
    quant_plan: RuntimeQuantPlan,
    lowering_plan: StackLoweringPlan,
    scenario_contract: ScenarioContract | None = None,
) -> None:
    """Stateless contract validation hook (zero process-wide mutable LRU caches)."""
    if not isinstance(quant_plan, RuntimeQuantPlan):
        raise ModelingError("register_composed_contracts_invalid_quant_plan")
    if not isinstance(lowering_plan, StackLoweringPlan):
        raise ModelingError("register_composed_contracts_invalid_lowering_plan")
    if scenario_contract is not None and not isinstance(scenario_contract, ScenarioContract):
        raise ModelingError("register_composed_contracts_invalid_scenario_contract")


def _hw_selector_for_machine(machine: Hardware) -> str:

    hw_gen = normalize_hw_family(machine)
    if hw_gen not in {"a2", "a3", "a5"} and machine.sku:
        hw_gen = _peers.bindings._arch_key(machine.sku)
    if hw_gen in {"a2", "a3", "a5"}:
        return hw_gen
    backend_kind = STACK_HOOKS.get().hardware_backend(machine)
    raw_arch = machine.arch_family.strip()
    return (
        backend_kind if backend_kind != "generic"
        else (raw_arch if raw_arch and raw_arch.lower() != "generic" else "generic")
    )


def _select_adapter_track(
    supported: tuple[StackTrack, ...], *, stack_id: str, tier: str, stored: str, default_track: StackTrack | None = None,
) -> StackTrack:
    if stored and stored not in supported:
        raise ModelingError(f"unsupported_stack_track:{stack_id}:{stored}:{supported}")
    requested = {"unmerge": "eager", "should_achieve": "target"}.get(tier)
    track = requested or stored or default_track or ("shipping" if "shipping" in supported else supported[0])
    for allowed in supported:
        if track == allowed:
            return allowed
    raise ModelingError(f"unsupported_stack_track:{stack_id}:{tier}:{track}:{supported}")


def _declare_case_contract_inputs(case: Case) -> tuple[JsonObject, CheckpointQuantMap]:
    """Bind a standalone Case from its declared model, runtime and checkpoint."""
    from mindie_agent.sim.catalog.checkpoint_reader import lookup_curated_checkpoint

    runtime = case.runtime
    stack_ctx = runtime.stack_context
    role = stack_ctx.deployment_role if stack_ctx.deployment_role else "colocated"
    domain = _peers.inputs.infer_workload_domain(case.model)
    checkpoint_id = case.model.checkpoint_repo_id
    curated = lookup_curated_checkpoint(checkpoint_id) if checkpoint_id else EMPTY_SLOT
    if curated.present:
        checkpoint = curated.value
    else:
        quant = case.model.quant
        checkpoint = _peers.inputs.synthetic_checkpoint_quant_map(
            case.model, canon=case.model.name,
            native_dtype=quant.value.native_format if quant.present else case.model.activation_dtype,
        )
    options: JsonObject = {
        "graph_capture_mode": runtime.graph_capture_mode,
        "enable_torch_compile": runtime.enable_torch_compile,
        "enable_npugraph_ex": runtime.npugraph_ex_enabled,
    }
    return {
        "stack_id": stack_ctx.stack_id if stack_ctx.stack_id else JsonNull.NULL,
        "stack_track": stack_ctx.feature_track if stack_ctx.feature_track else JsonNull.NULL,
        "workload_domain": domain,
        "work_unit_kind": _peers.inputs.default_work_unit_for_domain(domain),
        "deployment_mode": role,
        "contract_inputs": {"eff_role": role, "requested_options": options},
    }, checkpoint


def _receipt_to_spine_dict(receipt: SingleSpineContractReceipt) -> JsonObject:
    origins_obj: JsonObject = {k: v for k, v in receipt.field_origins_dict().items()}
    inputs: JsonObject = {
        "eff_role": receipt.eff_role,
        "eff_phase": receipt.eff_phase,
        "norm_role": receipt.norm_role,
        "canonical_track": receipt.canonical_track,
        "prompt_tokens": receipt.prompt_tokens.value if receipt.prompt_tokens.present else JsonNull.NULL,
        "concurrency": receipt.concurrency.value if receipt.concurrency.present else JsonNull.NULL,
        "mtp_tokens": receipt.mtp_tokens,
        "require_scenario": receipt.require_scenario,
        "requested_options": receipt.requested_options_dict(),
        "field_origins": origins_obj,
    }
    return {
        "stack_id": receipt.stack_id,
        "stack_track": receipt.stack_track,
        "workload_domain": receipt.workload_domain,
        "work_unit_kind": receipt.work_unit_kind,
        "deployment_mode": receipt.deployment_mode,
        "deployment_mode_origin": receipt.deployment_mode_origin,
        "contract_inputs": inputs,
    }


def resolve_case_contracts(
    case_or_dict: Case | Mapping[str, _CaseValue],
    *,
    stack_id: str | None = None,
    tier: str = "mainline",
    phase: str | None = None,
    prompt_tokens: int | None = None,
    publish_scenario: bool = True,
    deployment_mode_origin: DeploymentModeOrigin = "api_argument",
) -> tuple[ScenarioContract | None, RuntimeQuantPlan, StackLoweringPlan]:
    """Single authoritative publisher rehydrating ``(ScenarioContract, RuntimeQuantPlan, StackLoweringPlan)``."""
    from mindie_agent.sim.catalog.checkpoint_reader import lookup_curated_checkpoint

    parsed = _peers.decode_case(case_or_dict) if isinstance(case_or_dict, Mapping) else case_or_dict
    if parsed.runtime.spine_contract.present:
        receipt = parsed.runtime.spine_contract.value
        if not receipt.has_contract_inputs:
            raise ModelingError("single_spine_contract_inputs_missing")
        if receipt.checkpoint.present:
            checkpoint_map = receipt.checkpoint.value
            if receipt.checkpoint_digest and checkpoint_map.digest() != receipt.checkpoint_digest:
                raise ModelingError("single_spine_checkpoint_digest_mismatch")
        elif receipt.checkpoint_ref:
            curated = lookup_curated_checkpoint(receipt.checkpoint_ref)
            if not curated.present:
                raise ModelingError("single_spine_checkpoint_payload_missing")
            checkpoint_map = curated.value
            if receipt.checkpoint_digest and checkpoint_map.digest() != receipt.checkpoint_digest:
                raise ModelingError("single_spine_checkpoint_digest_mismatch")
        else:
            raise ModelingError("single_spine_checkpoint_inputs_missing")
        single_spine = _receipt_to_spine_dict(receipt)
    else:
        single_spine, checkpoint_map = _declare_case_contract_inputs(parsed)

    requested_stack = stack_id.strip() if stack_id is not None else ""
    stored_stack = _wire_text(single_spine.get("stack_id")).strip()
    workload_domain, work_unit_kind = _workload_coordinates(single_spine)
    hw_selector = _hw_selector_for_machine(parsed.machine)

    adapter = STACK_HOOKS.get().resolve_adapter(
        requested_stack=Slot.of(stack) if (stack := requested_stack or stored_stack) else EMPTY_SLOT,
        workload_domain=workload_domain,
        work_unit=Slot.of(work_unit_kind),
        hardware_family=Slot.of(hw_selector),
    )
    if tier == "unmerge" and "eager" not in adapter.capabilities().supported_tracks:
        adapter = STACK_HOOKS.get().resolve_adapter(
            requested_stack=Slot.of("raw-eager"),
            workload_domain=workload_domain,
            work_unit=Slot.of(work_unit_kind),
            hardware_family=Slot.of(hw_selector),
        )
    return _bind_case_contracts(
        parsed,
        single_spine,
        adapter,
        checkpoint_map,
        tier=tier,
        phase=phase,
        prompt_tokens_override=prompt_tokens,
        publish_scenario=publish_scenario,
        deployment_mode_origin=deployment_mode_origin,
    )


def resolve_step_contracts(
    case_or_dict: Case | Mapping[str, _CaseValue],
    step: StepRequest | None = None,
    *,
    stack_id: str | None = None,
    tier: str = "mainline",
    phase: str | None = None,
    deployment_mode_origin: DeploymentModeOrigin = "api_argument",
) -> tuple[ScenarioContract, RuntimeQuantPlan, StackLoweringPlan]:
    """Resolve contracts consumed by ``ResolvedStepEnvironment``.

    The environment owns effective step coordinates. This path leaves the case
    declaration intact and keeps capture and precision in the returned plans.
    """
    eff_phase = phase or (step.phase if step is not None else None)
    sc, qp, lp = resolve_case_contracts(
        case_or_dict, stack_id=stack_id, tier=tier, phase=eff_phase, deployment_mode_origin=deployment_mode_origin,
    )
    if sc is None:
        hint = max(1, int((step.context or step.tokens or 1) if step is not None else 1))
        sc, qp, lp = resolve_case_contracts(
            case_or_dict, stack_id=stack_id, tier=tier, phase=eff_phase, prompt_tokens=hint,
            deployment_mode_origin=deployment_mode_origin,
        )
    if sc is None:
        raise ModelingError("single_spine_scenario_contract_required")
    return sc, qp, lp


def _workload_coordinates(
    spine: Mapping[str, JsonValue], *, scenario: bool = False,
) -> tuple[WorkloadDomain, WorkUnitKind]:
    domain = _wire_text(spine.get("workload_domain")) or "llm"
    unit = _wire_text(spine.get("work_unit_kind")) or "token"
    domain_error = "scenario_workload_domain_invalid" if scenario else "workload_domain_invalid"
    unit_error = "scenario_work_unit_invalid" if scenario else "work_unit_kind_invalid"
    return (
        _declared_label(domain, WORKLOAD_DOMAINS, domain_error),
        _declared_label(unit, WORK_UNIT_KINDS, unit_error),
    )


def _resolve_stack_plans(
    adapter: RuntimeStackAdapter,
    model: ModelSpec,
    hardware: Hardware,
    parallel: ParallelSpec,
    checkpoint: CheckpointQuantMap,
    options: ResolvedStackOptions,
    *,
    role: str,
    phase: str,
) -> tuple[RuntimeQuantPlan, StackLoweringPlan]:
    quant = adapter.resolve_quant_instantiation(model, checkpoint, hardware, parallel, options,
                                               role=role, phase=phase)
    return quant, adapter.select_lowering_plan(model, quant, hardware, parallel, options)


def _effective_stack_sp(
    options: ResolvedStackOptions, parallel: ParallelSpec, requested: JsonObject,
) -> ResolvedStackOptions:
    """Keep FlashComm1's launch option and publish effective SP on the resolved mesh."""
    if parallel.tp != 1 or requested.get("enable_flashcomm1") is not True:
        return options
    return replace(options, effective_mechanisms=tuple(
        (name, False if name == "sp" else value) for name, value in options.effective_mechanisms
    ))


_PD_PROTOCOLS: tuple[PdConnectorProtocol, ...] = ("v1", "v2")
_PD_TRANSPORT_PATHS: tuple[PdTransportPath, ...] = ("ubmem", "roce")
_PD_RELEASE_POLICIES: tuple[PdReleasePolicy, ...] = ("ack", "delayed_free")


def _pd_transfer_options(value: JsonValue) -> JsonObject:
    fields = wire_mapping(value, "pd_kv_transfer_requires_mapping")
    unknown = tuple(key for key in fields if key not in {"protocol", "transport_path", "release_policy", "mode", "transport"})
    if unknown:
        raise ModelingError("pd_kv_transfer_unknown_fields:" + ",".join(sorted(unknown)))
    return fields


def _bind_pd_transfer(lowering: StackLoweringPlan, fields: JsonObject) -> StackLoweringPlan:
    current = lowering.scheduling.pd_kv_transfer
    if not current.present:
        raise ModelingError("pd_kv_transfer_requires_pd_stack")
    protocol = operator_choice(_wire_text(fields.get("protocol")), _PD_PROTOCOLS)
    path = operator_choice(_wire_text(fields.get("transport_path")), _PD_TRANSPORT_PATHS)
    policy = fields.get("release_policy")
    transfer = replace(
        current.value, protocol=protocol, transport_path=path,
        release_policy="ack" if policy is None else operator_choice(_wire_text(policy), _PD_RELEASE_POLICIES),
    )
    return replace(lowering, scheduling=replace(lowering.scheduling, pd_kv_transfer=Slot.of(transfer)))


def _bind_case_contracts(
    parsed: Case,
    single_spine: Mapping[str, _CaseValue],
    adapter: RuntimeStackAdapter,
    checkpoint_map: CheckpointQuantMap,
    *,
    tier: str = "mainline",
    phase: str | None = None,
    prompt_tokens_override: int | None = None,
    publish_scenario: bool = True,
    deployment_mode_origin: DeploymentModeOrigin = "api_argument",
) -> tuple[ScenarioContract | None, RuntimeQuantPlan, StackLoweringPlan]:
    """Bind the scenario and plans to the final parsed case on compose and replay."""
    inputs = wire_mapping(project_json(single_spine["contract_inputs"]), "single_spine_contract_inputs_missing")
    cap = adapter.capabilities()
    stack_id = cap.stack_id
    stored_track = _wire_text(project_json(single_spine.get("stack_track")))
    default_track = adapter.default_track if isinstance(adapter, StackDefaultTrack) else EMPTY_SLOT
    adapter_track = _select_adapter_track(
        cap.supported_tracks, stack_id=stack_id, tier=tier, stored=stored_track,
        default_track=default_track.value if default_track.present else None,
    )
    deployment_role = parsed.runtime.stack_context.deployment_role
    eff_role = (
        deployment_role or _wire_text(inputs.get("eff_role"))
        or _wire_text(project_json(single_spine.get("deployment_mode"))) or "colocated"
    )
    eff_phase = (phase or _wire_text(inputs.get("eff_phase")) or "decode").strip().lower()
    if eff_phase not in cap.supported_phases:
        eff_phase = cap.supported_phases[0]
    req_opts = _optional_record(inputs.get("requested_options"), "stack_requested_options")
    pd_transfer = (
        Slot.of(_pd_transfer_options(req_opts.pop("pd_kv_transfer"))) if "pd_kv_transfer" in req_opts else EMPTY_SLOT
    )
    if pd_transfer.present:
        fields = pd_transfer.value
        if "mode" in fields:
            req_opts["pd_kv_transfer_mode"] = operator_choice(_wire_text(fields["mode"]), PD_TRANSFER_MODES)
        if "transport" in fields:
            req_opts["pd_kv_transport"] = operator_choice(_wire_text(fields["transport"]), PD_TRANSPORT_KINDS)
    req_opts["phase"] = eff_phase
    if tier == "unmerge":
        req_opts["enforce_eager"] = True
    declared_prompt = inputs.get("prompt_tokens", JsonNull.NULL)
    eff_prompt_tokens = prompt_tokens_override if prompt_tokens_override is not None else (
        None if is_wire_null(declared_prompt) else wire_integer(declared_prompt, "prompt_tokens")
    )
    if "prompt_tokens" not in req_opts:
        pt_val = eff_prompt_tokens
        if pt_val is None and parsed.workload.requests:
            pt_val = max(int(r.prompt_tokens) for r in parsed.workload.requests)
        if pt_val is not None:
            req_opts["prompt_tokens"] = int(pt_val)
    if "pp_layer_partition" not in req_opts and parsed.runtime.pp_layer_partition.value_or(()):
        req_opts["pp_layer_partition"] = list(parsed.runtime.pp_layer_partition.value_or(()))
    field_origins = {
        key: _wire_text(value)
        for key, value in _optional_record(inputs.get("field_origins"), "stack_field_origins").items()
    }
    resolved_opts = adapter.resolve_options(
        parsed.model, parsed.machine, parsed.runtime.parallel,
        role=eff_role, track=adapter_track, requested_options=req_opts, field_origins=field_origins,
    )
    resolved_opts = _effective_stack_sp(resolved_opts, parsed.runtime.parallel, req_opts)
    quant_plan, lowering_plan = _resolve_stack_plans(
        adapter, parsed.model, parsed.machine, parsed.runtime.parallel, checkpoint_map, resolved_opts,
        role=eff_role, phase=eff_phase,
    )
    if pd_transfer.present:
        lowering_plan = _bind_pd_transfer(lowering_plan, pd_transfer.value)
    if not publish_scenario:
        return None, quant_plan, lowering_plan
    canonical_track = (
        "target" if adapter_track == "target"
        else _wire_text(inputs.get("canonical_track")) or adapter_track
    )
    workload_domain, work_unit_kind = _workload_coordinates(
        {
            "workload_domain": project_json(single_spine.get("workload_domain")),
            "work_unit_kind": project_json(single_spine.get("work_unit_kind")),
        },
        scenario=True,
    )
    concurrency = inputs.get("concurrency", JsonNull.NULL)
    mtp_tokens = inputs.get("mtp_tokens", JsonNull.NULL)
    scenario_contract = _build_scenario_contract(
        case=parsed,
        checkpoint_map=checkpoint_map,
        stack_id=stack_id,
        adapter_track=adapter_track,
        workload_domain=workload_domain,
        work_unit_kind=work_unit_kind,
        resolved_opts=resolved_opts,
        quant_plan=quant_plan,
        lowering_plan=lowering_plan,
        eff_role=eff_role,
        deployment_mode_origin=deployment_mode_origin,
        norm_role=_wire_text(inputs.get("norm_role")) or None,
        prompt_tokens=eff_prompt_tokens,
        concurrency=None if is_wire_null(concurrency) else wire_integer(concurrency, "concurrency"),
        canonical_track=canonical_track,
        mtp_tokens=wire_integer(mtp_tokens, "mtp_tokens") if mtp_tokens and not is_wire_null(mtp_tokens) else 0,
        require_scenario=bool(inputs.get("require_scenario")) and not is_wire_null(inputs["require_scenario"]),
    )
    return scenario_contract, quant_plan, lowering_plan


def bind_prefill_cache_store(case: Case, abi: CacheDtypeBinding) -> Case:
    """Bind a split producer's local KV store independently of its wire format."""
    if not abi.prefill_kv_handoff_dtype.present:
        return case
    dtype_val = abi.main_kv_dtype.value
    updated_policy = case.model.cache_policy.with_region(
        CacheRegionFormatSpec(region_key="gqa_kv:prefill", dtype=dtype_val),
    )
    return replace(case, model=replace(case.model, cache_policy=updated_policy))


def _apply_capture_bucket_rule_to_runtime_dict(
    rt: _CaseRecord,
    meta: _CaseRecord,
    cap_rule: CaptureBucketRule,
    *,
    ensure_compilation_config: bool = False,
) -> None:
    """Apply ``CaptureBucketRule.project_runtime_capture`` unconditionally to a raw runtime dict."""
    compilation = rt.get("compilation_config")
    proj = cap_rule.project_runtime_capture(
        existing_compilation_config=Slot.of(
            wire_mapping(project_json(compilation), "runtime_compilation_invalid"),
        ) if isinstance(compilation, Mapping) else EMPTY_SLOT,
        ensure_compilation_config=ensure_compilation_config,
    )
    rt["graph_mode"] = rt["graph_capture_mode"] = proj["graph_capture_mode"]
    rt["graph_capture_keys"] = list(proj["graph_capture_keys"])
    rt["piecewise_capture_keys"] = list(proj["piecewise_capture_keys"])
    rt["graph_buckets"] = list(proj["graph_buckets"])
    if not proj["compilation_config"].present:
        rt.pop("compilation_config", None)
    else:
        projected = proj["compilation_config"].value
        if isinstance(compilation, Mapping):
            config = dict(compilation)
            _apply_wire_changes(config, wire_mapping(project_json(config), "runtime_compilation_invalid"), projected)
            rt["compilation_config"] = config
        else:
            rt["compilation_config"] = projected
    _project_capture_labels(meta, proj["graph_capture_mode"], proj["captured_execution_mode"])


def _project_capture_labels(fields: _CaseRecord, capture_mode: str, captured_mode: str) -> None:
    fields["captured_execution_mode"] = captured_mode
    execution = fields.get("execution_policy")
    if isinstance(execution, Mapping):
        fields["execution_policy"] = {
            **execution,
            "graph_capture_mode": capture_mode,
            "captured_execution_mode": captured_mode,
        }


def _runtime_record(value: _CaseValue) -> TypeGuard[_CaseRecord]:
    return isinstance(value, dict)


def sync_case_lowerings_from_plan(case_dict: _CaseRecord, lowering_plan: StackLoweringPlan) -> None:
    """Project canonical ``StackLoweringPlan`` lowerings, layouts, and capture rule into composed runtime."""
    from mindie_agent.sim.schema.stack import compile_selector_lowering_policy

    rt = case_dict["runtime"]
    if not _runtime_record(rt):
        raise TypeError(f"expected mapping for runtime, got {type(rt).__name__}")
    fields = _peers.bindings._declaration_record(rt.get("metadata"), "runtime_metadata_invalid")
    kernels = _peers.bindings._declaration_record(rt.get("kernels"), "runtime_kernels_invalid")
    origins_raw = fields.get(_peers.bindings.RECIPE_BINDING_ORIGINS_KEY)
    origins = origins_raw if isinstance(origins_raw, Mapping) else {}
    nested_orig = origins.get("lowerings")
    nested = nested_orig if isinstance(nested_orig, Mapping) else {}
    lowerings = {
        k: v for k, v in _peers.bindings._declaration_record(kernels.get("lowerings"), "runtime_lowerings_invalid").items()
        if (origins.get(f"lowerings.{k}") or nested.get(k)) not in ("stack_profile", "body_default")
        and not _peers.bindings.is_automatic_lowering(fields, k)
    }
    grouped: dict[str, list[tuple[RecipeLoweringBinding, JsonObject]]] = {}
    project_recipe = stack_runtime_policy(lowering_plan.stack_id).project_recipe
    for binding in lowering_plan.recipe_bindings:
        if binding.recipe_id == "sparse_indexer":
            continue
        if project_recipe.present:
            wire_fields = wire_mapping(project_json(fields), "runtime_metadata_invalid")
            before = dict(wire_fields)
            projected = project_recipe.value(binding, wire_fields)
            _apply_wire_changes(fields, before, wire_fields)
            if projected:
                continue
        opts = {key: project_json(value) for key, value in binding.options}
        opts.pop("preprocess_mode", None)
        grouped.setdefault(binding.selector, []).append((binding, opts))
    for sel, entries in grouped.items():
        if sel not in lowerings:
            lowerings[sel] = compile_selector_lowering_policy(entries)
            fields = _peers.bindings.record_binding_origin(fields, "lowerings", sel, "stack_profile")
    fields.pop(_peers.bindings.AUTOMATIC_LOWERINGS_KEY, None)
    if lowerings:
        kernels["lowerings"] = lowerings
        rt["kernels"] = kernels
    elif "lowerings" in kernels:
        kernels["lowerings"] = {}
        rt["kernels"] = kernels
    if lowering_plan.collective_policy and "shipping_collective_policy" not in fields:
        fields["shipping_collective_policy"] = dict(lowering_plan.collective_policy)
    if lowering_plan.tensor_layouts:
        layouts = _peers.bindings._declaration_record(rt.get("tensor_layouts"), "runtime_tensor_layouts_invalid")
        for scope_key, role_key, layout_name in lowering_plan.tensor_layouts:
            layouts[f"{scope_key}.{role_key}" if scope_key else role_key] = layout_name
        rt["tensor_layouts"] = layouts
    cap_rule = lowering_plan.scheduling.capture_bucket_rule
    if cap_rule.present:
        _apply_capture_bucket_rule_to_runtime_dict(rt, fields, cap_rule.value)
        _sync_execution_policy(rt, fields, raw_eager=lowering_plan.track == "eager")
    rt["metadata"] = fields


def build_single_spine_receipt(
    *,
    stack_id: str,
    stack_track: str,
    workload_domain: str,
    work_unit_kind: str,
    deployment_mode: str,
    deployment_mode_origin: str,
    checkpoint_map: CheckpointQuantMap,
    quant_plan: RuntimeQuantPlan,
    lowering_plan: StackLoweringPlan,
    scenario_contract: ScenarioContract | None = None,
    contract_inputs: Mapping[str, _CaseValue] | None = None,
) -> SingleSpineContractReceipt:
    """Build a strongly-typed ``SingleSpineContractReceipt`` without raw metadata dicts."""
    eff_role = ""
    eff_phase = ""
    norm_role = ""
    canonical_track = ""
    prompt_tokens: Slot[int] = EMPTY_SLOT
    concurrency: Slot[int] = EMPTY_SLOT
    mtp_tokens = 0
    require_scenario = False
    req_opts = SpineRequestedOptions()
    origins: tuple[SpineFieldOriginEntry, ...] = ()
    if contract_inputs is not None:
        raw_inputs = wire_mapping(project_json(contract_inputs), "single_spine_contract_inputs_invalid")
        eff_role = _wire_text(raw_inputs["eff_role"]) if "eff_role" in raw_inputs else ""
        eff_phase = _wire_text(raw_inputs["eff_phase"]) if "eff_phase" in raw_inputs else ""
        norm_role = _wire_text(raw_inputs["norm_role"]) if "norm_role" in raw_inputs else ""
        canonical_track = _wire_text(raw_inputs["canonical_track"]) if "canonical_track" in raw_inputs else ""
        if "prompt_tokens" in raw_inputs and not is_wire_null(raw_inputs["prompt_tokens"]):
            prompt_tokens = Slot.of(wire_integer(raw_inputs["prompt_tokens"], "prompt_tokens"))
        if "concurrency" in raw_inputs and not is_wire_null(raw_inputs["concurrency"]):
            concurrency = Slot.of(wire_integer(raw_inputs["concurrency"], "concurrency"))
        if "mtp_tokens" in raw_inputs and not is_wire_null(raw_inputs["mtp_tokens"]):
            mtp_tokens = wire_integer(raw_inputs["mtp_tokens"], "mtp_tokens")
        if "require_scenario" in raw_inputs and not is_wire_null(raw_inputs["require_scenario"]):
            require_scenario = bool(raw_inputs["require_scenario"])
        if "requested_options" in raw_inputs and isinstance(raw_inputs["requested_options"], Mapping):
            req_opts = SpineRequestedOptions.from_mapping(raw_inputs["requested_options"])
        if "field_origins" in raw_inputs and isinstance(raw_inputs["field_origins"], Mapping):
            origins = tuple(
                SpineFieldOriginEntry(field_name=k, origin=_wire_text(raw_inputs["field_origins"][k]))
                for k in sorted(raw_inputs["field_origins"])
            )
    return SingleSpineContractReceipt(
        stack_id=stack_id,
        stack_track=stack_track,
        workload_domain=workload_domain,
        work_unit_kind=work_unit_kind,
        deployment_mode=deployment_mode,
        deployment_mode_origin=deployment_mode_origin,
        checkpoint_id=checkpoint_map.checkpoint_id,
        checkpoint_digest=checkpoint_map.digest(),
        checkpoint_format=checkpoint_map.source_format,
        checkpoint_origin=checkpoint_map.provenance.origin,
        quant_plan_digest=quant_plan.plan_digest,
        quant_provenance=quant_plan.provenance,
        kv_cache_abi_count=len(quant_plan.kv_cache_abi),
        index_cache_abi_count=len(quant_plan.index_cache_abi),
        recurrent_state_abi_count=len(quant_plan.recurrent_state_abi),
        prepared_weights=tuple(item.allocation_id for item in quant_plan.prepared_weights),
        packed_groups_count=len(quant_plan.packed_groups),
        lowering_plan_digest=lowering_plan.plan_digest,
        allowed_rewrite_tracks=tuple(lowering_plan.allowed_rewrite_tracks),
        recipe_bindings_count=len(lowering_plan.recipe_bindings),
        scenario_contract_digest=scenario_contract.digest() if scenario_contract is not None else "",
        has_contract_inputs=contract_inputs is not None,
        checkpoint=Slot.of(checkpoint_map),
        eff_role=eff_role,
        eff_phase=eff_phase,
        norm_role=norm_role,
        canonical_track=canonical_track,
        prompt_tokens=prompt_tokens,
        concurrency=concurrency,
        mtp_tokens=mtp_tokens,
        require_scenario=require_scenario,
        requested_options=req_opts,
        field_origins=origins,
    )


def summarize_single_spine_metadata(
    *,
    stack_id: str,
    stack_track: str,
    workload_domain: str,
    work_unit_kind: str,
    deployment_mode: str,
    deployment_mode_origin: str,
    checkpoint_map: CheckpointQuantMap,
    quant_plan: RuntimeQuantPlan,
    lowering_plan: StackLoweringPlan,
    scenario_contract: ScenarioContract | None = None,
    contract_inputs: Mapping[str, _CaseValue] | None = None,
) -> _CaseRecord:
    """Build a compact JSON-serializable summary & stateless rehydration payload."""
    summary: _CaseRecord = {
        "stack_id": stack_id,
        "stack_track": stack_track,
        "workload_domain": workload_domain,
        "work_unit_kind": work_unit_kind,
        "deployment_mode": deployment_mode,
        "deployment_mode_origin": deployment_mode_origin,
        "checkpoint_id": checkpoint_map.checkpoint_id,
        "checkpoint_digest": checkpoint_map.digest(),
        "checkpoint_format": checkpoint_map.source_format,
        "checkpoint_origin": checkpoint_map.provenance.origin,
        "quant_plan_digest": quant_plan.plan_digest,
        "quant_provenance": quant_plan.provenance,
        "kv_cache_abi_count": len(quant_plan.kv_cache_abi),
        "index_cache_abi_count": len(quant_plan.index_cache_abi),
        "recurrent_state_abi_count": len(quant_plan.recurrent_state_abi),
        "prepared_weights": [item.allocation_id for item in quant_plan.prepared_weights],
        "packed_groups_count": len(quant_plan.packed_groups),
        "lowering_plan_digest": lowering_plan.plan_digest,
        "allowed_rewrite_tracks": list(lowering_plan.allowed_rewrite_tracks),
        "recipe_bindings_count": len(lowering_plan.recipe_bindings),
        "scenario_contract_digest": scenario_contract.digest() if scenario_contract is not None else "",
    }
    if contract_inputs is not None:
        encoded = dict(contract_inputs)
        encoded["checkpoint"] = _encode_checkpoint_for_metadata(checkpoint_map)
        summary["contract_inputs"] = encoded
    return summary


def _apply_wire_changes(declarations: _CaseRecord, before: JsonObject, after: JsonObject) -> None:
    """Publish hook changes while retaining the Python shape of untouched declarations."""
    for key in before.keys() - after.keys():
        declarations.pop(key)
    for key, value in after.items():
        if key not in before or before[key] != value:
            declarations[key] = value


def apply_arch_weight_nz_policy(
    flags: dict[str, bool | int], *, arch: str, model_spec: ModelSpec, stack_id: str = "",
) -> None:
    project_weight_layout = stack_runtime_policy(stack_id).project_weight_layout
    if project_weight_layout.present:
        wire_flags: JsonObject = dict(flags)
        project_weight_layout.value(wire_flags, arch=arch, model_spec=model_spec)
        for key in flags.keys() - wire_flags.keys():
            flags.pop(key)
        for key, value in wire_flags.items():
            if not isinstance(value, int):
                raise ModelingError(f"stack_weight_layout_flag_invalid:{key}")
            flags[key] = value


def sync_moe_route_on_runtime(
    runtime_dict: _CaseRecord,
    *,
    arch: str,
    model_spec: ModelSpec,
    tp: int,
    strict_level3: bool = False,
    stack_id: str = "",
) -> JsonObject:
    project_route = stack_runtime_policy(stack_id).project_moe_route
    if not project_route.present:
        return {}
    wire_runtime = wire_mapping(project_json(runtime_dict), "runtime_invalid")
    before = dict(wire_runtime)
    route = project_route.value(
        wire_runtime, arch=arch, model_spec=model_spec, tp=tp, strict_level3=strict_level3,
    )
    _apply_wire_changes(runtime_dict, before, wire_runtime)
    return route


def va_recommended_config(
    model: ModelSpec | str, hardware: str = "a3", *, role: str | None = None,
) -> _CaseRecord:
    """Resolve the built-in Ascend profile for legacy compose callers."""
    from mindie_agent.sim.model_catalog import load_model

    hw_raw = str(hardware or "").strip()
    if not hw_raw:
        raise ModelingError("va_recommended_config_hardware_required")
    sku = _peers.inputs.resolve_hardware_sku(hw_raw)
    arch = _arch_key(sku)
    role_norm = str(role or "colocated").strip().lower()
    if role_norm not in _VALID_ROLES:
        raise ModelingError(f"va_recommended_config_invalid_role:{role!r}")
    spec = model if isinstance(model, ModelSpec) else load_model(str(model))
    recommend = stack_runtime_policy().recommend_config
    if not recommend.present:
        raise ModelingError("default_stack_recommendation_unavailable")
    return {
        key: plain_json_value(value)
        for key, value in recommend.value(spec, sku, arch, role=Slot.of(role_norm), model=Slot.of(spec)).items()
    }


def _sequence_parallel_mesh_supported(model: ModelSpec, *, tp: int, ep: int, pp: int, pcp: int) -> bool:
    dense_tp = ep == 1 and all(layer.ffn != "moe" for layer in model.layer_plans)
    pipeline_supported = pp == 1 or (
        not dense_tp and not any(layer.attention == "kda" and layer.hyper_connections for layer in model.layer_plans)
    )
    return (
        pcp >= 1 and tp > 1 and (dense_tp or (ep >= tp and ep % tp == 0))
        and pipeline_supported
    )


def _sequence_parallel_topology(model: ModelSpec, *, tp: int, ep: int, pp: int, pcp: int) -> None:
    if not _sequence_parallel_mesh_supported(model, tp=tp, ep=ep, pp=pp, pcp=pcp):
        raise ModelingError(f"sequence_parallel_invalid_topology:tp={tp},ep={ep},pp={pp},pcp={pcp}")
    validate_right_padded_sequence_parallel(model)


def _supports_sequence_parallel(
    model_spec: ModelSpec, profile: Mapping[str, _CaseValue], *,
    tp: int, ep: int, pp: int, pcp: int, notes: Iterable[Mapping[str, _CaseValue]],
) -> bool:
    """Structural sequence-parallel applicability without catching/swallowing ModelingError."""
    del notes
    if profile.get("sp") is False:
        return False
    if ep < tp or not _sequence_parallel_mesh_supported(model_spec, tp=tp, ep=ep, pp=pp, pcp=pcp):
        return False
    return bool(model_spec.layer_plans) and all(
        layer.scope in _VALID_SP_SCOPES for layer in model_spec.layer_plans
    )


def rebind_sequence_parallel(case: Case, parallel: ParallelSpec) -> Case:
    """Bind sequence parallelism to the candidate while retaining caller intent."""
    runtime = case.runtime
    exec_policy_slot = runtime.execution_overrides.execution_policy
    source_slot = exec_policy_slot.value.sp_source if exec_policy_slot.present else EMPTY_SLOT
    source: SpSourceKind | JsonNull = (
        source_slot.value if source_slot.present else JsonNull.NULL
    )
    kernels = dict(runtime.kernels)
    was_enabled = bool(kernels["sequence_parallel"]) if "sequence_parallel" in kernels else False
    enabled = was_enabled
    flashcomm_flag = (
        exec_policy_slot.present
        and exec_policy_slot.value.enable_flashcomm1.present
        and exec_policy_slot.value.enable_flashcomm1.value is True
    )
    flashcomm = source == "explicit" and flashcomm_flag
    tp, ep, pp, pcp = parallel.tp, parallel.ep, parallel.pp, parallel.pcp
    if is_wire_null(source) or source in ("explicit", "structural"):
        if flashcomm:
            has_sp = (
                runtime.spine_contract.present
                and runtime.spine_contract.value.requested_options.sp.present
            )
            enabled = tp > 1 and (was_enabled or (runtime.parallel.tp == 1 and not has_sp))
        if enabled:
            _sequence_parallel_topology(case.model, tp=tp, ep=ep, pp=pp, pcp=pcp)
        if enabled == was_enabled:
            return case
    else:
        stack_ctx = runtime.stack_context
        profile_stub: _CaseRecord = {}
        if stack_ctx.va_profile_sp.present:
            profile_stub["sp"] = stack_ctx.va_profile_sp.value
        enabled = (
            source in ("default", "production")
            and stack_ctx.va_profile_present
            and _supports_sequence_parallel(case.model, profile_stub, tp=tp, ep=ep, pp=pp, pcp=pcp, notes=[])
        )
    if enabled:
        kernels["sequence_parallel"] = dict(right_padded_sequence_parallel())
    else:
        kernels.pop("sequence_parallel", None)
    new_source: SpSourceKind | JsonNull = (
        ("production" if enabled else "default") if source in ("default", "production") else source
    )
    updated_exec = runtime.execution_overrides
    if exec_policy_slot.present:
        updated_exec = replace(
            updated_exec,
            execution_policy=Slot.of(replace(
                exec_policy_slot.value,
                sp=Slot.of(enabled),
                sp_source=Slot.of(new_source) if isinstance(new_source, str) else EMPTY_SLOT,
            )),
        )
    updated_sharding = replace(runtime.sharding_overrides, sp_enabled=Slot.of(enabled))
    updated_spine = runtime.spine_contract
    if updated_spine.present:
        next_sp: Slot[bool] = EMPTY_SLOT if (flashcomm and tp == 1) else Slot.of(enabled)
        updated_spine = Slot.of(replace(
            updated_spine.value,
            requested_options=replace(updated_spine.value.requested_options, sp=next_sp),
        ))
    updated_runtime = replace(
        runtime,
        kernels=kernels,
        execution_overrides=updated_exec,
        sharding_overrides=updated_sharding,
        spine_contract=updated_spine,
    )
    return replace(case, runtime=updated_runtime)


def filter_fp4_norm_quant_domain(
    kernels: Mapping[str, _CaseValue], quant: QuantSpec | None,
) -> _CaseRecord:
    """Exclude FP4-activation consumers from ``norm_quant`` fusion domains."""
    out = dict(kernels)
    if quant is None:
        return out
    domains = _peers.bindings._declaration_record(out.get("fusion_domains"), "fusion_domains_invalid")
    nq = domains.get("norm_quant")
    if not isinstance(nq, Mapping):
        return out
    blocked: set[str] = set()
    for family, categories in _NORM_QUANT_FAMILY_CATEGORIES:
        if any(
            str(quant.for_category(cat).activation_format).strip().lower() in _FP4_ACT_FORMATS
            for cat in categories
        ):
            blocked.add(family)
    if not blocked:
        return out
    consumers = [
        item for item in _peers.bindings._declaration_items(nq.get("consumers"))
        if not (isinstance(item, Mapping) and str(item.get("family", "")) in blocked)
    ]
    domains["norm_quant"] = {**nq, "consumers": consumers}
    out["fusion_domains"] = domains
    return out


def snapshot_kernel_keys(kernels: Mapping[str, _CaseValue] | None) -> dict[str, set[str]]:
    raw = kernels or {}
    return {
        section: set(_peers.bindings._declaration_record(raw.get(section), "runtime_kernel_section_invalid"))
        for section in TRACKED_KERNEL_SECTIONS
    }


def stamp_stack_profile_origins(
    runtime_dict: _CaseRecord,
    *,
    prior_keys: Mapping[str, set[str]] | None = None,
) -> None:
    """Stamp ``stack_profile`` origin on kernel bindings added by compose/profile."""

    kernels = runtime_dict.get("kernels")
    if not isinstance(kernels, Mapping):
        return
    fields = _peers.bindings._declaration_record(runtime_dict.get("metadata"), "runtime_metadata_invalid")
    baseline = prior_keys or {}
    changed = False
    for section in TRACKED_KERNEL_SECTIONS:
        sec_map = kernels.get(section)
        if not isinstance(sec_map, Mapping):
            continue
        existing = baseline.get(section, set())
        for name in sorted(set(sec_map.keys()) - existing):
            fields = _peers.bindings.record_binding_origin(fields, section, str(name), "stack_profile")
            changed = True
    if changed:
        runtime_dict["metadata"] = fields


def _sync_execution_policy(runtime: _CaseRecord, meta: _CaseRecord, *, raw_eager: bool) -> None:
    execution = _execution_policy(runtime, meta, raw_eager=raw_eager)
    _publish_execution_policy(meta, execution)


def _execution_policy(runtime: _CaseRecord, declarations: _CaseRecord, *, raw_eager: bool) -> _CaseRecord:
    capture_mode = runtime["graph_capture_mode"]
    captured_mode = declarations["captured_execution_mode"]
    compile_on = not raw_eager and bool(runtime.get("enable_torch_compile", True))
    requested_extension = runtime.get("enable_npugraph_ex")
    full_capture = any(
        label == captured_mode and mode == "full" for mode, label in CAPTURE_MODE_TO_RUNTIME.values()
    )
    extension_on = compile_on and full_capture and requested_extension is not False
    runtime["enable_torch_compile"] = compile_on
    runtime["enable_npugraph_ex"] = extension_on
    policy = _peers.bindings._declaration_record(declarations.get("execution_policy"), "execution_policy_invalid")
    return {
        **policy,
        "graph_capture_mode": capture_mode,
        "captured_execution_mode": captured_mode,
        "enable_torch_compile": compile_on,
        "enable_npugraph_ex": extension_on,
    }


def _publish_execution_policy(fields: _CaseRecord, execution: _CaseRecord) -> None:
    fields["execution_policy"] = execution


def finalize_compilation_spine(runtime_dict: _CaseRecord, *, raw_eager: bool) -> None:
    """Project declared capture and compiler eligibility before binding a stack plan."""
    fields = _peers.bindings._declaration_record(runtime_dict.get("metadata"), "runtime_metadata_invalid")
    wire_runtime = wire_mapping(project_json(runtime_dict), "runtime_invalid")
    wire_fields = wire_mapping(project_json(fields), "runtime_metadata_invalid")
    before_runtime, before_fields = dict(wire_runtime), dict(wire_fields)
    rule = STACK_HOOKS.get().capture_rule(wire_runtime, wire_fields, raw_eager=raw_eager)
    _apply_wire_changes(runtime_dict, before_runtime, wire_runtime)
    _apply_wire_changes(fields, before_fields, wire_fields)
    _apply_capture_bucket_rule_to_runtime_dict(
        runtime_dict, fields, rule, ensure_compilation_config=bool(runtime_dict.get("compilation_config")),
    )
    _sync_execution_policy(runtime_dict, fields, raw_eager=raw_eager)
    runtime_dict["metadata"] = fields


def bind_sku_host_dma_rates(
    machine: Mapping[str, _CaseValue],
) -> tuple[_CaseRecord, _CaseRecord]:
    """Bind SKU-calibrated L0/profile PCIe H2D/D2H & host DDR rates onto ``machine``."""
    resolved = resolve_sku_host_dma_rates(wire_mapping(project_json(machine), "hardware_invalid"))
    host_rates: _CaseRecord = {key: plain_json_value(value) for key, value in resolved.items()}
    rate_fields = (
        ("h2d", "h2d_bps"),
        ("d2h", "d2h_bps"),
        ("host_memory", "host_memory_bps"),
        ("host_vector", "host_vector_ops_per_s"),
    )
    service_rates = {
        name: wire_number(value, key)
        for name, key in rate_fields
        if (value := resolved.get(key, JsonNull.NULL)) and not is_wire_null(value)
    }
    missing = [name for name in ("h2d", "host_memory") if name not in service_rates]
    if missing:
        raise ModelingError(
            "missing_required_hardware_host_dma_rate:" + ",".join(missing)
        )
    updated = dict(machine)
    dev = _peers.bindings._declaration_record(updated.get("device"), "hardware_device_invalid")
    rates = _peers.bindings._declaration_record(dev.get("rates"), "hardware_device_rates_invalid")
    for name, rate in service_rates.items():
        rates.setdefault(name, rate)
    dev["rates"] = rates
    updated["device"] = dev
    devices = updated.get("devices")
    if isinstance(devices, list) and devices:
        patched_devices: list[_CaseValue] = []
        for entry in _peers.bindings._declaration_items(devices):
            if isinstance(entry, Mapping):
                ed = dict(entry)
                ed_rates = _peers.bindings._declaration_record(ed.get("rates"), "hardware_device_rates_invalid")
                for key, default_rate in rates.items():
                    ed_rates.setdefault(key, default_rate)
                ed["rates"] = ed_rates
                patched_devices.append(ed)
            else:
                patched_devices.append(entry)
        updated["devices"] = patched_devices
    return updated, host_rates


def needs_activation_quantization(model_spec: ModelSpec) -> bool:
    """Return True when top-level or any category override quantizes activations."""
    if not model_spec.quant.present:
        return False
    quant = model_spec.quant.value
    act_dtype = model_spec.activation_dtype
    if str(quant.activation_format) != act_dtype:
        return True
    for _, override in quant.category_overrides:
        for key, value in override:
            if key == "activation_format" and str(value) != act_dtype:
                return True
    return False






def _build_speculative_policy(
    workload_domain: str,
    model_spec: ModelSpec,
    mtp_tokens: int,
    resolved_opts: ResolvedStackOptions,
    lowering_plan: StackLoweringPlan,
) -> SpeculativeWorkloadPolicy | None:
    """Resolve ``SpeculativeWorkloadPolicy`` structurally (zero model-name dispatch tables)."""
    if workload_domain == "diffusion":
        return None
    sched_k = lowering_plan.scheduling.speculative_proposal_count
    plan_stack_id = lowering_plan.stack_id
    eff_k = sched_k if (sched_k > 0 or plan_stack_id in {"raw-eager", "ideal-target"}) else int(mtp_tokens)
    if eff_k <= 0:
        return SpeculativeWorkloadPolicy.create(
            spec_method="none", num_speculative_tokens=0, allow_synthetic_gqa=False,
        )
    aux = model_spec.auxiliary
    dspark = aux.value.dspark if aux.present else EMPTY_SLOT
    mtp = aux.value.mtp if aux.present else EMPTY_SLOT
    draft = mtp if mtp.present else dspark
    is_synth = draft.present and draft.value.is_synthetic
    raw_method = ""
    for mech_key, mech_val in reversed(resolved_opts.effective_mechanisms):
        if mech_key == "spec_method":
            raw_method = _wire_text(project_json(mech_val))
            break
    raw_method = raw_method.strip().lower()
    canon_method = canonical_speculative_method(raw_method) if raw_method else ""
    if is_synth:
        spec_method = "eagle3"
    elif canon_method in {"ngram", "ngram_gpu"}:
        spec_method = canon_method
    elif canon_method in {"dspark", "dflash"}:
        spec_method = "dspark"
    elif canon_method in {"eagle", "eagle3"}:
        spec_method = canon_method
    elif canon_method == "mtp" or canon_method.endswith("_mtp"):
        spec_method = "mtp"
    elif draft.present and (draft.value.kind.lower() == "eagle3" or draft.value.execution_mode.lower() == "eagle3_serial"):
        spec_method = "eagle3"
    elif dspark.present or (draft.present and draft.value.kind.lower() in {"dspark", "mtp_dspark", "standalone_draft"}):
        spec_method = "dspark"
    else:
        spec_method = "mtp"
    return SpeculativeWorkloadPolicy.create(
        spec_method=spec_method,
        num_speculative_tokens=eff_k,
        allow_synthetic_gqa=is_synth,
        synthetic_draft_provenance=draft.value.draft_provenance if is_synth else "",
    )


def _build_scenario_contract(
    *,
    case: Case,
    checkpoint_map: CheckpointQuantMap,
    stack_id: str,
    adapter_track: StackTrack,
    workload_domain: WorkloadDomain,
    work_unit_kind: WorkUnitKind,
    resolved_opts: ResolvedStackOptions,
    quant_plan: RuntimeQuantPlan,
    lowering_plan: StackLoweringPlan,
    eff_role: str,
    norm_role: str | None,
    prompt_tokens: int | None,
    concurrency: int | None,
    canonical_track: str,
    mtp_tokens: int = 0,
    require_scenario: bool = False,
    deployment_mode_origin: DeploymentModeOrigin = "api_argument",
) -> ScenarioContract | None:
    """Validate all 4 deployment modes strictly via ``schema.scenario`` (zero 4096 fallback)."""
    mode = validate_deployment_mode(eff_role)
    ready: Slot[ReadyStateAssumption] = EMPTY_SLOT
    ttft_boundary: Literal["arrival_to_first_token", "prefill_completion_only", "unavailable"] = "arrival_to_first_token"
    tpot_boundary: Literal["inter_token_decode", "ready_state_decode", "unavailable"] = "inter_token_decode"
    if mode == "pd_decode":
        if prompt_tokens is None:
            if not require_scenario:
                return None
        else:
            abis = quant_plan.all_cache_abis()
            ready = Slot.of(ReadyStateAssumption(
                source="pre_populated_hbm",
                context_tokens=int(prompt_tokens),
                layout=abis[0].planes[0].layout if abis else "BNSD",
                cache_abi_digests=tuple(abi.digest() for abi in abis),
            ))
        ttft_boundary, tpot_boundary = "unavailable", "ready_state_decode"
    elif mode == "pd_prefill":
        ttft_boundary, tpot_boundary = "prefill_completion_only", "unavailable"
    return ScenarioContract(
        deployment_mode=mode,
        deployment_mode_origin=deployment_mode_origin,
        workload_domain=workload_domain,
        work_unit_kind=work_unit_kind,
        model=case.model,
        checkpoint=checkpoint_map,
        stack_id=stack_id,
        stack_track=adapter_track,
        stack_options=resolved_opts,
        quant_plan=quant_plan,
        lowering_plan=lowering_plan,
        hardware=case.machine,
        workload=Slot.of(case.workload) if prompt_tokens is not None else EMPTY_SLOT,
        parallel=Slot.of(case.runtime.parallel),
        primitive_table_digest="",
        optimization_mode="modeling" if canonical_track == "target" else "simulation",
        execution_stage="after" if canonical_track == "target" else "before",
        sla=SLAContract(
            ttft_ms=case.slo.ttft_ms, tpot_ms=case.slo.tpot_ms,
            itl_ms=case.slo.itl_ms, e2e_ms=case.slo.e2e_ms,
            ttft_boundary=ttft_boundary, tpot_boundary=tpot_boundary,
        ),
        limits=ConcurrencyLimits(
            runtime_max_num_seqs=Slot.of(case.runtime.max_num_seqs),
            runtime_max_num_seqs_origin="compose_case",
            workload_requested_concurrency=EMPTY_SLOT if concurrency is None else Slot.of(int(concurrency)),
        ),
        num_devices=Slot.of(len(case.machine.dies)),
        allow_solver_pd_split=(mode == "pd_disaggregated"),
        ready_state=ready,
        pd_transfer=lowering_plan.scheduling.pd_kv_transfer if mode == "pd_disaggregated" else EMPTY_SLOT,
        provenance=(("role_arg", str(norm_role or "default_colocated")),),
        speculative_policy=EMPTY_SLOT if (raw_speculative_policy := _build_speculative_policy(
            workload_domain, case.model, mtp_tokens, resolved_opts, lowering_plan,
        )) is None else Slot.of(raw_speculative_policy),
    )
