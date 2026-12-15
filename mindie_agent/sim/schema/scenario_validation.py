# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Scenario feasibility validation and domain-default stack resolution helpers.

[Role] Validate PD/colocated pools, SLA semantics, domain work units, stack
  capability predicates, and default stack resolution for ``ScenarioContract``.
[Invariants] Explicit deployment mode required; no silent ``auto`` guessing.
[Timeouts & Locks] Pure in-memory validation; no I/O or locks.
[Side-Effect Policy] Read-only checks.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Protocol, runtime_checkable

from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.checkpoint import CheckpointQuantMap
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.stack_contracts import (
    PdKvTransferSpec,
    ResolvedStackOptions,
    RuntimeQuantPlan,
    StackLoweringPlan,
)

from .common import ModelingError
from .scenario_tradeoffs import (
    DEPLOYMENT_MODE_ORIGINS,
    EXECUTION_STAGES,
    OPTIMIZATION_MODES,
    POSITIVE,
    VISION_ACCOUNTING_SCOPES,
    OptimizationMode,
    canonical_comparison_stages,
    validate_deployment_mode,
)
from .scenario_tradeoffs import (
    int_val as _int_val,
)
from .scenario_tradeoffs import (
    req_str as _req_str,
)
from .stack_contracts import (
    STACK_TRACKS,
    WORK_UNIT_KINDS,
    WORKLOAD_DOMAINS,
    StackCapabilitySpec,
    StackTrack,
    WorkloadDomain,
    WorkUnitKind,
)
from .workload import SYNTHETIC_EAGLE3_GQA_PROVENANCE, SpeculativeWorkloadPolicy


@runtime_checkable
class _PoolSpecView(Protocol):
    @property
    def role(self) -> str: ...
    @property
    def num_devices(self) -> int: ...
    @property
    def device_ids(self) -> tuple[int, ...]: ...


@runtime_checkable
class _SlaView(Protocol):
    @property
    def ttft_ms(self) -> Slot[float]: ...
    @property
    def tpot_ms(self) -> Slot[float]: ...
    @property
    def itl_ms(self) -> Slot[float]: ...


@runtime_checkable
class _ReadyStateView(Protocol):
    @property
    def source(self) -> str: ...
    @property
    def context_tokens(self) -> int: ...
    @property
    def layout(self) -> str: ...


@runtime_checkable
class _ScenarioContractView(Protocol):
    @property
    def deployment_mode(self) -> str: ...
    @property
    def deployment_mode_origin(self) -> str: ...
    @property
    def workload_domain(self) -> str: ...
    @property
    def work_unit_kind(self) -> str: ...
    @property
    def model(self) -> ModelSpec: ...
    @property
    def checkpoint(self) -> CheckpointQuantMap: ...
    @property
    def stack_id(self) -> str: ...
    @property
    def stack_track(self) -> str: ...
    @property
    def stack_options(self) -> ResolvedStackOptions: ...
    @property
    def quant_plan(self) -> RuntimeQuantPlan: ...
    @property
    def lowering_plan(self) -> StackLoweringPlan: ...
    @property
    def optimization_mode(self) -> OptimizationMode: ...
    @property
    def execution_stage(self) -> str: ...
    @property
    def sla(self) -> _SlaView: ...
    @property
    def num_devices(self) -> Slot[int]: ...
    @property
    def pools(self) -> tuple[_PoolSpecView, ...]: ...
    @property
    def allow_solver_pd_split(self) -> bool: ...
    @property
    def ready_state(self) -> Slot[_ReadyStateView]: ...
    @property
    def pd_transfer(self) -> Slot[PdKvTransferSpec]: ...
    @property
    def vision_accounting(self) -> str: ...
    @property
    def speculative_policy(self) -> Slot[SpeculativeWorkloadPolicy]: ...


SIMULATION_ALLOWED_READINESS = frozenset({"shipping", "proposed_pr"})
DOMAIN_WORK_UNITS: dict[WorkloadDomain, frozenset[WorkUnitKind]] = {
    "llm": frozenset({"prefill_decode_step"}),
    "vlm": frozenset({"prefill_decode_step", "vision_encode"}),
    "diffusion": frozenset({"denoise_timestep", "vae_decode", "text_encode"}),
    "custom": frozenset({
        "prefill_decode_step",
        "denoise_timestep",
        "vae_decode",
        "text_encode",
        "vision_encode",
        "custom_step",
    }),
}
MIN_DISAGGREGATED_DEVICES = 2

def _validate_pools_and_mode(contract: _ScenarioContractView) -> None:
    mode = contract.deployment_mode
    pools = contract.pools
    if any(not isinstance(p, _PoolSpecView) for p in pools):
        raise ModelingError("scenario_pools_invalid")
    if mode == "colocated":
        if contract.ready_state.present:
            raise ModelingError("colocated_forbids_ready_state_assumption")
        if contract.pd_transfer.present:
            raise ModelingError("colocated_forbids_pd_transfer_spec")
        if pools and (len(pools) != 1 or pools[0].role != "colocated"):
            raise ModelingError("colocated_requires_single_colocated_pool")
    elif mode == "pd_disaggregated":
        _validate_pd_disaggregated(contract)
    elif mode == "pd_prefill":
        if contract.sla.tpot_ms.present or contract.sla.itl_ms.present:
            raise ModelingError(
                "pd_prefill_rejects_decode_sla:tpot_ms and itl_ms are not measurable at pd_prefill boundary"
            )
        if not contract.sla.ttft_ms.present and contract.deployment_mode_origin != "serving_pool":
            raise ModelingError("pd_prefill_requires_ttft_slo_ms")
        if contract.ready_state.present:
            raise ModelingError("pd_prefill_forbids_ready_state_assumption")
        if pools and (len(pools) != 1 or pools[0].role != "prefill"):
            raise ModelingError("pd_prefill_requires_single_prefill_pool")
    elif mode == "pd_decode":
        if not contract.ready_state.present:
            raise ModelingError(
                "pd_decode_requires_ready_state_assumption: specify ReadyStateAssumption(source, context_tokens, layout)"
            )
        if contract.sla.ttft_ms.present:
            raise ModelingError(
                "pd_decode_ttft_unavailable: prompt-arrival ttft_ms is unavailable in pd_decode mode (must be None)"
            )
        if pools and (len(pools) != 1 or pools[0].role != "decode"):
            raise ModelingError("pd_decode_requires_single_decode_pool")


def _validate_pd_disaggregated(contract: _ScenarioContractView) -> None:
    pools = contract.pools
    transfer_slot = (contract.pd_transfer if contract.pd_transfer.present
                     else contract.lowering_plan.scheduling.pd_kv_transfer)
    if not transfer_slot.present:
        raise ModelingError(
            "pd_disaggregated_requires_transfer_spec: provide PdKvTransferSpec (blocking or layerwise_overlap)"
        )
    if pools:
        p_pools = [p for p in pools if p.role == "prefill"]
        d_pools = [p for p in pools if p.role == "decode"]
        if len(pools) != 2 or len(p_pools) != 1 or len(d_pools) != 1:
            raise ModelingError(
                "pd_disaggregated_requires_disjoint_p_and_d_pools: expected exactly one prefill and one decode pool"
            )
        p_pool, d_pool = p_pools[0], d_pools[0]
        if p_pool.device_ids and d_pool.device_ids and (set(p_pool.device_ids) & set(d_pool.device_ids)):
            raise ModelingError("pd_disaggregated_pools_must_be_physically_disjoint")
        if contract.num_devices.present and (p_pool.num_devices + d_pool.num_devices) > contract.num_devices.value:
            raise ModelingError("pd_disaggregated_pools_exceed_num_devices")
    elif not (contract.allow_solver_pd_split and contract.num_devices.present and contract.num_devices.value >= MIN_DISAGGREGATED_DEVICES):
        raise ModelingError(
            "pd_disaggregated_requires_pools_or_split_budget: provide two disjoint P/D PoolSpec entries "
            "or set allow_solver_pd_split=True with num_devices >= 2"
        )
    transfer = transfer_slot.value
    for edge in transfer.layer_edges:
        if edge.source_abi_key != edge.dest_abi_key and not (edge.requires_repack or transfer.conversion_required):
            raise ModelingError(
                f"pd_disaggregated_incompatible_role_abi:layer={edge.native_layer}:"
                f"{edge.source_abi_key}!={edge.dest_abi_key}"
            )


def _validate_domain_and_modes(contract: _ScenarioContractView) -> None:
    if contract.workload_domain not in WORKLOAD_DOMAINS:
        raise ModelingError(f"scenario_workload_domain_invalid:{contract.workload_domain!r}")
    if contract.work_unit_kind not in WORK_UNIT_KINDS:
        raise ModelingError(f"scenario_work_unit_invalid:{contract.work_unit_kind!r}")
    allowed_units = DOMAIN_WORK_UNITS[contract.workload_domain]
    if contract.work_unit_kind not in allowed_units:
        raise ModelingError(
            f"workload_domain_work_unit_mismatch:domain={contract.workload_domain}:"
            f"work_unit={contract.work_unit_kind}:allowed={sorted(allowed_units)}"
        )
    if contract.workload_domain == "diffusion" and contract.quant_plan.kv_cache_abi:
        raise ModelingError("diffusion_forbids_llm_kv_cache_abi")
    if contract.optimization_mode not in OPTIMIZATION_MODES:
        raise ModelingError(f"scenario_optimization_mode_invalid:{contract.optimization_mode!r}")
    if contract.execution_stage not in EXECUTION_STAGES:
        raise ModelingError(f"scenario_execution_stage_invalid:{contract.execution_stage!r}")
    plan = contract.lowering_plan
    if contract.optimization_mode == "simulation":
        if not plan.allowed_rewrite_classes.issubset(SIMULATION_ALLOWED_READINESS):
            raise ModelingError(
                f"simulation_mode_forbids_non_shipping_rewrites:{sorted(plan.allowed_rewrite_classes)}"
            )
        if any(track != "config" for track in plan.allowed_rewrite_tracks):
            raise ModelingError(
                f"simulation_mode_allows_config_track_only:{plan.allowed_rewrite_tracks!r}"
            )
    if contract.execution_stage in {"config_only", "framework_rewrite"}:
        stages = canonical_comparison_stages(contract.optimization_mode, include_proposed_pr=True)
        stage = next((item for item in stages if item.stage == contract.execution_stage), None)
        if stage is None:
            raise ModelingError(f"scenario_execution_stage_unavailable:{contract.execution_stage}")
        if not plan.allowed_rewrite_classes.issubset(stage.allowed_readiness):
            raise ModelingError(
                f"{stage.stage}_stage_forbids_new_kernels:{sorted(plan.allowed_rewrite_classes)}"
            )
        if not set(plan.allowed_rewrite_tracks).issubset(stage.allowed_rewrite_tracks):
            raise ModelingError(f"{stage.stage}_stage_forbids_rewrite_tracks:{plan.allowed_rewrite_tracks!r}")
        if plan.allowed_framework_rewrites and "framework" not in stage.allowed_rewrite_tracks:
            raise ModelingError(f"{stage.stage}_stage_forbids_framework_rewrites")
    aux = contract.model.auxiliary.value if contract.model.auxiliary.present else None
    attached_drafts = tuple(d for d in (aux.mtp.value if aux.mtp.present else None, aux.dspark.value if aux.dspark.present else None) if d is not None) if aux else ()
    has_synthetic_draft = any(d.is_synthetic for d in attached_drafts)
    if has_synthetic_draft and contract.optimization_mode != "modeling":
        raise ModelingError(
            "simulation_mode_forbids_synthetic_gqa_draft:"
            "actual_deployment_requires_real_speculative_checkpoint"
        )
    if has_synthetic_draft and (
        not contract.speculative_policy.present or not contract.speculative_policy.value.allow_synthetic_gqa
    ):
        raise ModelingError("scenario_synthetic_draft_requires_policy_opt_in")
    policy = contract.speculative_policy.value if contract.speculative_policy.present else None
    if policy is not None:
        if not isinstance(policy, SpeculativeWorkloadPolicy):
            raise ModelingError("scenario_speculative_policy_invalid")
        if policy.allow_synthetic_gqa:
            if contract.optimization_mode != "modeling":
                raise ModelingError(
                    "simulation_mode_forbids_synthetic_gqa_draft:"
                    "actual_deployment_requires_real_speculative_checkpoint"
                )
            if policy.synthetic_draft_provenance != SYNTHETIC_EAGLE3_GQA_PROVENANCE:
                raise ModelingError(
                    f"synthetic_gqa_requires_explicit_provenance:"
                    f"{policy.synthetic_draft_provenance!r}"
                )
        can_synthesize_gqa = (
            policy.allow_synthetic_gqa
            and contract.model.attention == "gqa"
            and policy.spec_method == "eagle3"
        )
        if (
            policy.num_speculative_tokens
            and policy.spec_method not in {"ngram", "ngram_gpu"}
            and not attached_drafts
            and not can_synthesize_gqa
        ):
            raise ModelingError(
                f"speculative_contract_missing_real_draft_spec:method={policy.spec_method}:mode={contract.optimization_mode}"
            )


def validate_scenario_contract(contract: _ScenarioContractView) -> None:
    """Enforce every cross-field invariant on ``ScenarioContract``."""
    if not isinstance(contract, _ScenarioContractView):
        raise ModelingError("scenario_contract_type_invalid")
    validate_deployment_mode(contract.deployment_mode)
    if contract.deployment_mode_origin not in DEPLOYMENT_MODE_ORIGINS:
        raise ModelingError(f"scenario_deployment_origin_invalid:{contract.deployment_mode_origin!r}")
    if contract.stack_track not in STACK_TRACKS:
        raise ModelingError(f"scenario_stack_track_invalid:{contract.stack_track!r}")
    if contract.vision_accounting not in VISION_ACCOUNTING_SCOPES:
        raise ModelingError(f"scenario_vision_accounting_invalid:{contract.vision_accounting!r}")
    if not isinstance(contract.stack_id, str) or not contract.stack_id.strip():
        raise ModelingError("scenario_stack_id_required")
    if contract.stack_options.stack_id != contract.stack_id:
        raise ModelingError("scenario_stack_options_id_mismatch")
    if contract.quant_plan.stack_id != contract.stack_id:
        raise ModelingError("scenario_quant_plan_stack_id_mismatch")
    if contract.lowering_plan.stack_id != contract.stack_id:
        raise ModelingError("scenario_lowering_plan_stack_id_mismatch")
    ckpt_digest = contract.checkpoint.digest()
    if contract.quant_plan.checkpoint_digest and contract.quant_plan.checkpoint_digest != ckpt_digest:
        raise ModelingError("scenario_quant_plan_checkpoint_digest_mismatch")
    if contract.num_devices.present:
        _int_val(contract.num_devices.value, "scenario_num_devices_invalid", minimum=POSITIVE)
    _validate_domain_and_modes(contract)
    _validate_pools_and_mode(contract)


def _check_stack_capability(
    cap: StackCapabilitySpec,
    *,
    domain: WorkloadDomain,
    work_unit: Slot[WorkUnitKind],
    required_phases: Sequence[str],
    hardware_backend: Slot[str],
    checkpoint_format: Slot[str],
    track: Slot[StackTrack],
    required_recipes: Sequence[str],
) -> Slot[str]:
    if not cap.supports_domain(domain):
        return Slot.of(
            f"stack_domain_mismatch:stack={cap.stack_id}:domain={domain}:"
            f"supported_domains={cap.supported_domains}"
        )
    if work_unit.present and not cap.supports_work_unit(work_unit.value):
        return Slot.of(
            f"stack_work_unit_mismatch:stack={cap.stack_id}:work_unit={work_unit.value}:"
            f"supported_work_units={cap.supported_work_units}"
        )
    missing_phases = [p for p in required_phases if p not in cap.supported_phases]
    if missing_phases:
        return Slot.of(f"stack_phase_unsupported:stack={cap.stack_id}:missing={missing_phases}")
    if (backend := hardware_backend.value_or("")) and backend.lower() not in cap.supported_hardware_backends:
        return Slot.of(f"stack_hardware_unsupported:stack={cap.stack_id}:backend={hardware_backend.value}")
    if (checkpoint := checkpoint_format.value_or("")) and checkpoint not in cap.supported_checkpoint_formats:
        return Slot.of(f"stack_checkpoint_format_unsupported:stack={cap.stack_id}:format={checkpoint_format.value}")
    if track.present and track.value not in cap.supported_tracks:
        return Slot.of(f"stack_track_unsupported:stack={cap.stack_id}:track={track.value}")
    missing_recipes = [r for r in required_recipes if r not in cap.supported_recipe_ids]
    if missing_recipes:
        return Slot.of(f"stack_recipes_unsupported:stack={cap.stack_id}:missing={missing_recipes}")
    return EMPTY_SLOT


def resolve_default_stack_for_domain(
    domain: WorkloadDomain,
    *,
    work_unit: Slot[WorkUnitKind] = EMPTY_SLOT,
    available_stacks: Sequence[StackCapabilitySpec] = (),
    requested_stack: Slot[str] = EMPTY_SLOT,
    domain_defaults: Slot[Mapping[WorkloadDomain, str]] = EMPTY_SLOT,
    required_phases: Sequence[str] = (),
    hardware_backend: Slot[str] = EMPTY_SLOT,
    checkpoint_format: Slot[str] = EMPTY_SLOT,
    track: Slot[StackTrack] = EMPTY_SLOT,
    required_recipes: Sequence[str] = (),
) -> str:
    """Resolve and capability-check a runtime stack ID for ``domain`` without vendor hardcoding."""
    if domain not in WORKLOAD_DOMAINS:
        raise ModelingError(f"workload_domain_invalid:{domain!r}")
    if work_unit.present:
        if work_unit.value not in WORK_UNIT_KINDS:
            raise ModelingError(f"work_unit_kind_invalid:{work_unit.value!r}")
        if work_unit.value not in DOMAIN_WORK_UNITS[domain]:
            raise ModelingError(
                f"workload_domain_work_unit_mismatch:domain={domain}:work_unit={work_unit.value}"
            )
    by_id = {cap.stack_id: cap for cap in available_stacks}
    def check(capability: StackCapabilitySpec) -> Slot[str]:
        return _check_stack_capability(
            capability, domain=domain, work_unit=work_unit, required_phases=required_phases,
            hardware_backend=hardware_backend, checkpoint_format=checkpoint_format,
            track=track, required_recipes=required_recipes,
        )

    if requested_stack.present:
        req = _req_str(requested_stack.value, "requested_stack_invalid")
        if by_id:
            if req not in by_id:
                raise ModelingError(f"stack_not_registered:{req}:available={sorted(by_id)}")
            if (err := check(by_id[req])).present:
                raise ModelingError(err.value)
        return req
    preferred = domain_defaults.value.get(domain) if domain_defaults.present else None
    if preferred is not None:
        if by_id:
            if preferred not in by_id:
                raise ModelingError(f"default_stack_not_registered:{preferred}:domain={domain}")
            if (err := check(by_id[preferred])).present:
                raise ModelingError(err.value)
        return preferred
    for cap in available_stacks:
        if not check(cap).present:
            return cap.stack_id
    raise ModelingError(
        f"no_compatible_stack_for_domain:domain={domain}:work_unit={(work_unit.value if work_unit.present else None)}:"
        f"available={[cap.stack_id for cap in available_stacks]}"
    )



def missing_scenario_error(fields: Sequence[str]) -> ModelingError:
    """Canonical Domain-1 fail-fast error for omitted user scenario inputs."""
    ordered = ",".join(str(field) for field in fields)
    return ModelingError(
        f"missing_required_scenario_fields:{ordered} — specify explicitly or ask the user"
    )
