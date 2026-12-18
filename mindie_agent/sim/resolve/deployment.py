# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Resolve the static contracts of a deployment.

[Role] Bind placement, stack options, runtime and immutable checkpoint contracts once per scenario.
[Invariants] No dynamic request or graph is cached with a deployment.
[Timeouts & Locks] No remote calls or waits.
[Side-Effect Policy] Produce immutable values and leave caller-owned inputs untouched.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from enum import StrEnum
from functools import lru_cache
from types import MappingProxyType
from typing import Final, Literal

from mindie_agent.contracts.stage_e_admission import (
    CertificationStatus,
    SimulationAdmissionMode,
    StackReleasePin,
)
from mindie_agent.core.memo_scope import IdentityKey
from mindie_agent.sim.backends import parse_hardware
from mindie_agent.sim.backends.ascend import DERIVED_ASCEND_SKUS
from mindie_agent.sim.catalog.qwen4_components import is_qwen4_exp_ple
from mindie_agent.sim.feature_mechanisms import (
    GDN_CHUNK32_TOKENS,
    MECHANISM_CATALOG,
    MechanismContext,
)
from mindie_agent.sim.hardware_derivation import derive_hardware_sku
from mindie_agent.sim.ir.bindings import DEFAULT_HCCL_BUFFSIZE_MIB
from mindie_agent.sim.ir.feature_plan import (
    CapturedExecutionMode,
    ResolvedMoeComm,
    SpeculativeDraftMode,
    StageEAdmissionModeKind,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonValue, Slot
from mindie_agent.sim.primitives.loader import ANALYTICAL_TRANSFER_SOURCES, load_primitives
from mindie_agent.sim.primitives.schema import PrimitiveTable
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.hardware import Hardware
from mindie_agent.sim.schema.json_wire import is_wire_null, wire_mapping
from mindie_agent.sim.schema.model import ModelSpec, RequestSpec, WorkloadSpec
from mindie_agent.sim.schema.operators import KernelReadiness
from mindie_agent.sim.schema.parallel import right_padded_sequence_parallel
from mindie_agent.sim.schema.runtime_contracts import (
    Case,
    ProviderPackageDeclaration,
    RuntimeAdmissionPolicy,
    RuntimeEnvironmentDeclaration,
    RuntimeShardingOverrides,
    RuntimeSpeculativeInput,
    RuntimeStackContext,
    Software,
)
from mindie_agent.sim.schema.runtime_receipt import (
    SingleSpineContractReceipt,
    SpineRequestedOptions,
)
from mindie_agent.sim.schema.scenario_contracts import (
    ConcurrencyLimits,
    DeploymentMode,
    ReadyStateAssumption,
    ScenarioContract,
)
from mindie_agent.sim.schema.scenario_tradeoffs import OptimizationMode
from mindie_agent.sim.schema.speculative import SpeculativeSpec as SchemaSpeculativeSpec
from mindie_agent.sim.schema.stack_admission import (
    CaptureMode,
    RewriteTrack,
    StackTrack,
    WorkloadDomain,
    WorkUnitKind,
)
from mindie_agent.sim.schema.stack_contracts import (
    ResolvedStackOptions,
    StackLoweringPlan,
    StackValue,
    compute_model_checkpoint_fingerprint,
    load_five_tuple_ledger,
)
from mindie_agent.sim.schema.stack_scheduling import PdKvTransferSpec, SchedulingContract
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.schema.workload import SpeculativeWorkloadPolicy
from mindie_agent.sim.spec.overrides import is_set, resolve_or

from . import modes
from .quantization import (
    case_checkpoint,
    resolve_checkpoint_model,
    resolve_quant_plan,
    scenario_checkpoint,
)
from .scenario import ResolvedScenario
from .stack_rules import DEFAULT_INDEX_KERNEL_BLOCK_SIZE, DEFAULT_STACK_ID, normalize_stack_id
from .stack_solvers import (
    Qwen4ExpLengthSyncDecision,
    SolvedForceEplbPlan,
    solve_force_eplb_plan,
    solve_qwen4_exp_length_sync_for_scenario,
)

_CAPTURE_MODE_TO_SCHEMA: Final[Mapping[str, CaptureMode]] = MappingProxyType({
    "none": "none", "eager": "none", "piecewise": "piecewise",
    "full": "full", "full_decode_only": "full", "full_and_piecewise": "full_and_piecewise",
})
_CAPTURE_MODE_TO_RUNTIME: Final[Mapping[str, tuple[str, CapturedExecutionMode]]] = MappingProxyType({
    "none": ("none", "NONE"), "eager": ("none", "NONE"), "piecewise": ("piecewise", "PIECEWISE"),
    "full": ("full", "DECODE_ONLY_GRAPH_CAPTURE"),
    "full_decode_only": ("full", "DECODE_ONLY_GRAPH_CAPTURE"),
    "full_and_piecewise": ("piecewise", "FULL_AND_PIECEWISE"),
})


_DEFAULT_CANN_BY_ARCH: Final[Mapping[str, str]] = MappingProxyType({"A2": "9.3", "A3": "9.3", "A5": "9.3"})
_SPEC_METHOD_TO_DRAFT_MODE: Final[Mapping[str, SpeculativeDraftMode]] = MappingProxyType({
    "mtp": "mtp", "eagle": "eagle", "eagle3": "eagle3", "dflash": "dspark",
    "dflash2": "dflash2", "dspark": "dspark", "ngram": "ngram", "draft_model": "draft_model",
})


_VALID_REWRITE_CLASSES: Final[Mapping[str, KernelReadiness]] = MappingProxyType({
    "shipping": "shipping", "proposed_pr": "proposed_pr",
    "synthesized_target": "synthesized_target", "tiler_extension": "tiler_extension",
})
_VALID_REWRITE_TRACKS: Final[Mapping[str, RewriteTrack]] = MappingProxyType({
    "config": "config", "framework": "framework", "kernel_new": "kernel_new", "kernel_tune": "kernel_tune",
})


def _canonical_backend_stack_id(stack_id: str) -> str:
    return StackReleasePin.IDEAL_TARGET.value if normalize_stack_id(stack_id) == modes.StackFramework.IDEAL_TARGET else stack_id


def _resolve_hardware_contract(scenario: ResolvedScenario) -> Hardware:
    hw = scenario.hardware
    hw_spec: dict[str, JsonValue] = {"backend": "ascend", "num_devices": hw.num_devices}
    if is_set(scenario.spec.hardware.ranks_per_node):
        hw_spec["ranks_per_node"] = min(hw.num_devices, hw.ranks_per_node)
    if hw.sku in DERIVED_ASCEND_SKUS:
        der = DERIVED_ASCEND_SKUS[hw.sku]
        base = parse_hardware({**hw_spec, "sku": der["base"]})
        return derive_hardware_sku(base, sku=hw.sku, aic_count=der["aic_count"], memory_bytes=der["memory_bytes"])
    return parse_hardware({**hw_spec, "sku": hw.sku})


def _resolve_providers(scenario: ResolvedScenario) -> ProviderPackageDeclaration:
    env = scenario.spec.env
    if is_set(env.installed_providers):
        return ProviderPackageDeclaration(installed_providers=tuple(sorted(env.installed_providers)), installed_providers_declared=True)
    defaults = ["cann_ops_transformer", "fla_npu"] if scenario.model_traits.has_recurrent else ["cann_ops_transformer"]
    return ProviderPackageDeclaration(installed_providers=tuple(sorted(defaults)), installed_providers_declared=False)


def _gdn_prefill_policy(
    scenario: ResolvedScenario, model: ModelSpec, env: RuntimeEnvironmentDeclaration, *, raw_eager: bool,
) -> dict[str, JsonValue]:
    """Resolve the native composite before either the SSA or the independent call ledger is built."""
    if (
        raw_eager or scenario.parallel.pcp != 1 or "fla_npu" not in env.installed_providers
        or scenario.stack_policy_bundle.linear.gdn_prefill_strategy != modes.GdnPrefill.PACKED_HEAD_FIRST.value
    ):
        return {}
    context = MechanismContext(
        model, scenario.hardware.sku, scenario.hardware.arch_family.lower(),
        {"tp": scenario.parallel.tp}, frozenset(), {},
    )
    if MECHANISM_CATALOG["gdn_chunk32_prefill"].eligible(context):
        return {"recurrent_chunk": GDN_CHUNK32_TOKENS}
    return {}


def _resolve_runtime_environment(scenario: ResolvedScenario) -> RuntimeEnvironmentDeclaration:
    env = scenario.spec.env
    arch_family = scenario.hardware.arch_family
    if arch_family not in _DEFAULT_CANN_BY_ARCH:
        raise ModelingError(f"unsupported_cann_arch:{arch_family}")
    cann_version = resolve_or(env.cann_version, _DEFAULT_CANN_BY_ARCH[arch_family])
    tq_raw = resolve_or(env.task_queue_level, 2)
    return RuntimeEnvironmentDeclaration(
        expansion_mode=resolve_or(env.hccl_op_expansion_mode, ""),
        stack_expansion_mode=scenario.moe_comm.hccl_op_expansion_mode,
        task_queue_level=int(tq_raw) if isinstance(tq_raw, int) else 2,
        hccl_buffsize_mib=resolve_or(env.hccl_buffsize_mib, DEFAULT_HCCL_BUFFSIZE_MIB),
        hccl_buffsize_ep_mib=Slot.of(env.hccl_buffsize_ep_mib) if is_set(env.hccl_buffsize_ep_mib) else EMPTY_SLOT,
        hccl_intra_roce_enable=resolve_or(env.hccl_intra_roce_enable, False),
        hccl_intra_pcie_enable=resolve_or(env.hccl_intra_pcie_enable, False),
        hccl_algorithms=EMPTY_SLOT,
        hccl_algo_overrides=env.hccl_algorithms if is_set(env.hccl_algorithms) else (),
        allocator_settings=",".join(f"{k}:{v}" for k, v in env.allocator_settings) if is_set(env.allocator_settings) else "",
        cann_version=cann_version, packages=_resolve_providers(scenario),
        configured_hccl_buffsize_mib=Slot.of(env.hccl_buffsize_mib) if is_set(env.hccl_buffsize_mib) else EMPTY_SLOT,
    )


def _resolve_stack_track(scenario: ResolvedScenario) -> StackTrack:
    raw = resolve_or(scenario.spec.opt.feature_track, scenario.stack_profile.default_feature_track)
    if raw == modes.FeatureTrack.EAGER.value:
        return "eager"
    if raw == modes.FeatureTrack.PROPOSED.value:
        return "proposed"
    if raw == modes.FeatureTrack.TARGET.value:
        return "target"
    return "shipping"


def _resolve_deployment_mode(scenario: ResolvedScenario) -> DeploymentMode:
    role = modes.DeploymentRole(scenario.serving.deployment_role)
    if role is modes.DeploymentRole.PD_PREFILL:
        return "pd_prefill"
    if role is modes.DeploymentRole.PD_DECODE:
        return "pd_decode"
    if role is modes.DeploymentRole.PD_DISAGGREGATED:
        return "pd_disaggregated"
    return "colocated"


class _PdProtocol(StrEnum):
    V1 = "v1"
    V2 = "v2"


class _KvConnector(StrEnum):
    """Connector declarations preserved by --kv-transfer-config."""

    ASCEND_STORE = "ascendstoreconnector"
    MULTI = "multiconnector"
    MOONCAKE = "mooncakeconnector"
    MOONCAKE_V1 = "mooncakeconnectorv1"
    MOONCAKE_V2 = "mooncakeconnectorv2"
    MOONCAKE_STORE_V1 = "mooncakeconnectorstorev1"
    MOONCAKE_PULL = "mooncakepullconnector"
    MOONCAKE_LAYERWISE = "mooncakelayerwiseconnector"
    OFFLOADING = "offloadingconnector"
    ASCEND_OFFLOADING = "ascendoffloadingconnector"
    PREEMPT_OFFLOAD = "preemptoffloadconnector"
    PREEMPT_OFFLOAD_V1 = "preemptoffloadconnectorv1"
    UCM = "ucmconnector"
    UCM_V1 = "ucmconnectorv1"
    HI_SPARSE = "hisparseconnector"
    HI_SPARSE_SHORT = "hisparse"
    LM_CACHE = "lmcacheconnector"
    LM_CACHE_V1 = "lmcacheconnectorv1"


_KV_CONNECTORS: Final = frozenset(_KvConnector)


class _PdPath(StrEnum):
    UBMEM = "ubmem"
    ROCE = "roce"


class _PdRelease(StrEnum):
    COMPLETE = "transfer_complete"
    ACK = "ack"
    DELAYED = "delayed_free"


@dataclass(frozen=True, slots=True)
class _PdTransferOptions:
    protocol: Slot[_PdProtocol]
    path: Slot[_PdPath]
    release: Slot[_PdRelease]

    @classmethod
    def decode(cls, protocol: str, path: str, release: str) -> _PdTransferOptions:
        protocol = protocol.strip().lower()
        path = path.strip().lower()
        release = release.strip().lower()
        try:
            # A version suffix in a connector class names the implementation.
            # Only an explicit protocol token selects wire and release semantics.
            version: Slot[_PdProtocol] = EMPTY_SLOT
            if protocol and protocol not in _KV_CONNECTORS:
                version = Slot.of(_PdProtocol(protocol))
            return cls(
                version,
                Slot.of(_PdPath(path)) if path else EMPTY_SLOT,
                Slot.of(_PdRelease(release)) if release else EMPTY_SLOT,
            )
        except ValueError as exc:
            raise ModelingError(f"invalid_pd_transfer_options:{protocol}:{path}:{release}") from exc

    def spec(self) -> PdKvTransferSpec:
        return PdKvTransferSpec(
            "blocking",
            protocol=self.protocol.value.value if self.protocol.present else None,
            transport_path=self.path.value.value if self.path.present else None,
            release_policy=self.release.value.value if self.release.present else None,
        )


def _parse_pd_transfer_spec(raw: str, dep_mode: DeploymentMode) -> Slot[PdKvTransferSpec]:
    text = raw.strip()
    if not text and dep_mode != modes.DeploymentRole.PD_DISAGGREGATED.value:
        return EMPTY_SLOT
    protocol, _, remaining = text.partition(":")
    path, _, release = remaining.partition(":")
    return Slot.of(_PdTransferOptions.decode(protocol, path, release).spec())


def _pd_transfer_from_kernels(kernels: Mapping[str, JsonValue]) -> Slot[PdKvTransferSpec]:
    if "pd_kv_transfer" not in kernels or is_wire_null(kernels["pd_kv_transfer"]):
        return EMPTY_SLOT
    raw = wire_mapping(kernels["pd_kv_transfer"], "invalid_pd_kv_transfer")

    def token(field: str) -> str:
        if field not in raw or is_wire_null(raw[field]):
            return ""
        value = raw[field]
        if not isinstance(value, str):
            raise ModelingError(f"invalid_pd_transfer_field:{field}")
        return value

    return Slot.of(_PdTransferOptions.decode(token("protocol"), token("transport_path"), token("release_policy")).spec())


def _has_unit_offset(model: ModelSpec) -> bool:
    if any(plan.norm_unit_offset for plan in model.layer_plans):
        return True
    for name, value in model.catalog_facts:
        if name == "normalization" and not is_wire_null(value):
            fields = wire_mapping(value, "invalid_catalog_normalization")
            return "norm_weight_offset" in fields and bool(fields["norm_weight_offset"])
    return False


def _resolve_speculative_input(scenario: ResolvedScenario) -> RuntimeSpeculativeInput:
    sp = scenario.speculation
    raw_sp = scenario.spec.speculation
    explicit_off = (is_set(raw_sp.method) and raw_sp.method == modes.Speculator.NONE) or (
        is_set(raw_sp.proposal_tokens) and raw_sp.proposal_tokens <= 0
    )
    if sp.method == modes.Speculator.NONE.value or sp.proposal_tokens <= 0:
        if not explicit_off:
            return RuntimeSpeculativeInput()
        return RuntimeSpeculativeInput(
            spec_method="none",
            num_speculative_tokens=0,
            num_speculative_tokens_declared=True,
            draft_proposal_tokens=0,
            draft_proposal_tokens_declared=True,
        )
    mapped_draft = _SPEC_METHOD_TO_DRAFT_MODE.get(sp.method)
    draft_mode: SpeculativeDraftMode = mapped_draft if mapped_draft is not None else ""
    return RuntimeSpeculativeInput(
        spec_method=sp.method,
        draft_mode=draft_mode,
        num_speculative_tokens=sp.proposal_tokens,
        num_speculative_tokens_declared=True,
        draft_proposal_tokens=sp.proposal_tokens,
        draft_proposal_tokens_declared=True,
        draft_accept_tokens=Slot.of(sp.expected_acceptance_length),
        draft_enforce_eager=Slot.of(sp.draft_enforce_eager),
        draft_model_name=sp.draft_model,
    )


def resolve_admission_mode(scenario: ResolvedScenario) -> SimulationAdmissionMode:
    if scenario.admission_tier != modes.AdmissionTier.CERTIFIED_SHIPPING.value:
        return SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
    if not scenario.hardware.primitive_table.provenance.calibrated:
        return SimulationAdmissionMode.CERTIFIED_SHIPPING
    ledger = load_five_tuple_ledger()
    has_ledger_entry = any(
        entry.family == scenario.model_spec.name
        and entry.hw_sku == scenario.hardware.sku
        and entry.status in {CertificationStatus.CERTIFIED, CertificationStatus.LOCKED}
        for entry in ledger.entries
    )
    if has_ledger_entry:
        return SimulationAdmissionMode.CERTIFIED_SHIPPING
    return SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE


def _build_stack_options(
    scenario: ResolvedScenario, track: StackTrack, *,
    force_plan: SolvedForceEplbPlan, length_sync: Qwen4ExpLengthSyncDecision,
    stack_version: str,
) -> ResolvedStackOptions:
    mc, cap, sp = scenario.moe_comm, scenario.capture, scenario.speculation
    stack_id = _canonical_backend_stack_id(scenario.stack_profile.stack_id)
    requested: list[tuple[str, StackValue]] = [
        ("enable_fused_mc2", mc.requested_fused_mc2),
        ("enable_mlapo", resolve_or(scenario.spec.opt.mlapo, mc.mlapo_enabled)), ("sp", scenario.parallel.sp),
    ]
    if is_set(scenario.spec.opt.multistream_shared_expert):
        requested.append(("multistream_overlap_shared_expert", scenario.spec.opt.multistream_shared_expert))
    if is_set(scenario.spec.opt.engram_cpu_offload):
        requested.append(("engram_cpu_offload", scenario.spec.opt.engram_cpu_offload))
    effective: list[tuple[str, StackValue]] = [
        ("enable_fused_mc2", mc.effective_fused_mc2), ("multistream_overlap_shared_expert", mc.multistream_shared_expert),
        ("enable_mlapo", mc.mlapo_enabled), ("sp", scenario.parallel.sp),
        ("force_eplb_mode", force_plan.mode), ("stack_revision", stack_version),
        ("kv_block_size", scenario.block_geometry.allocator_block_size),
        ("index_kernel_block_size", scenario.block_geometry.kernel_block_size),
    ]
    if scenario.model_traits.has_engram:
        effective.append(("engram_cpu_offload", scenario.weight_layout.engram_cpu_offload))
    if is_set(scenario.spec.opt.enable_super_kernel):
        sk_flag = bool(scenario.spec.opt.enable_super_kernel)
        requested.append(("enable_super_kernel", sk_flag))
        effective.append(("enable_super_kernel", cap.super_kernel))
    if force_plan.enabled:
        effective.append(("force_eplb_transport", force_plan.transport))
    if length_sync.applies:
        effective.append(("qwen4_exp_length_sync", length_sync.to_dict()))
    dispositions: list[tuple[str, str, str]] = []
    if mc.requested_fused_mc2 == 3 and mc.effective_fused_mc2 == 2:
        dispositions.append(("enable_fused_mc2", "downgraded", "megamoe_model_ineligible"))
    elif mc.requested_fused_mc2 > mc.effective_fused_mc2:
        dispositions.append(("enable_fused_mc2", "downgraded", "hardware_or_stack_ineligible"))
    spec_slot: Slot[SchemaSpeculativeSpec] = EMPTY_SLOT
    if sp.method != modes.Speculator.NONE.value and sp.proposal_tokens > 0:
        per_token = min(1.0, max(0.0, (sp.expected_acceptance_length - 1.0) / sp.proposal_tokens))
        spec_slot = Slot.of(SchemaSpeculativeSpec(
            draft_len=sp.proposal_tokens, acceptance=tuple(per_token for _ in range(sp.proposal_tokens)),
            acceptance_mode="marginal", source=sp.method, label=sp.method,
        ))
    return ResolvedStackOptions(
        stack_id=stack_id, track=track, requested_mechanisms=tuple(requested),
        effective_mechanisms=tuple(effective), dispositions=tuple(dispositions),
        graph_capture_mode=_CAPTURE_MODE_TO_SCHEMA[cap.capture_mode],
        graph_capture_keys=cap.decode_capture_buckets, piecewise_capture_keys=cap.piecewise_capture_buckets,
        speculative=spec_slot,
    )


def _build_default_workload(scenario: ResolvedScenario) -> WorkloadSpec:
    wl = scenario.spec.workload
    prompt, output, bs = resolve_or(wl.prompt_tokens, 1024), resolve_or(wl.output_tokens, 128), resolve_or(wl.concurrency, 1)
    return WorkloadSpec(requests=tuple(RequestSpec(request_id=f"req_{i}", arrival_ms=0.0, prompt_tokens=prompt, output_tokens=output) for i in range(bs)), synthetic=True)


@dataclass(frozen=True, slots=True)
class Deployment:
    """Static inputs shared by all requests for one immutable, resolved scenario."""

    contract: ScenarioContract
    runtime: Software

    def as_case(self) -> Case:
        """Project deployment facts at an API that explicitly consumes a Case."""
        return Case(
            machine=self.contract.hardware, model=self.contract.model,
            workload=self.contract.workload.value, runtime=self.runtime,
        )


def resolve_deployment(scenario: ResolvedScenario) -> Deployment:
    """Reuse compiled weights and ABI tables only for the very same scenario."""
    return _deployment_for(IdentityKey(scenario))


def _build_deployment(key: IdentityKey[ResolvedScenario]) -> Deployment:
    scenario = key.value
    hw_binding = scenario.hardware
    hardware = _resolve_hardware_contract(scenario)
    model = resolve_checkpoint_model(
        scenario.model_spec, scenario.quant, scenario.spec.opt, arch_family=scenario.hardware.arch_family,
        stack_profile=scenario.stack_profile, speculation=scenario.speculation,
    )
    par = scenario.parallel
    schema_parallel, requested_scoped_tp, has_scoped_tp = par.runtime_placement()
    rc1_unprefixed_embed = (
        requested_scoped_tp.embed_tp_size > 1
        and scenario.stack_profile.unprefixed_recurrent_embedding
        and scenario.model_traits.has_gdn
        and any(plan.norm_unit_offset for plan in model.layer_plans)
    )
    actual_scoped_tp = (
        replace(requested_scoped_tp, embed_tp_size=1)
        if rc1_unprefixed_embed
        else requested_scoped_tp
    )
    embed_tp = actual_scoped_tp.embed_tp_size
    lmhead_tp = actual_scoped_tp.lmhead_tp_size
    o_proj_tp = actual_scoped_tp.o_proj_tp_size
    mlp_tp = actual_scoped_tp.mlp_tp_size
    track = _resolve_stack_track(scenario)
    runtime_env = _resolve_runtime_environment(scenario)
    cap, mc, sp = scenario.capture, scenario.moe_comm, scenario.speculation
    rt_cap_mode, captured_exec_mode = _CAPTURE_MODE_TO_RUNTIME[cap.capture_mode]
    admission_mode = resolve_admission_mode(scenario)
    stage_e_mode_str: StageEAdmissionModeKind = (
        SimulationAdmissionMode.CERTIFIED_SHIPPING.value
        if admission_mode == SimulationAdmissionMode.CERTIFIED_SHIPPING
        else SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE.value
    )
    raw_stack_id = scenario.stack_profile.stack_id
    stack_id = _canonical_backend_stack_id(raw_stack_id)
    if raw_stack_id == DEFAULT_STACK_ID:
        stack_version = scenario.stack_policy_bundle.release_pin
    elif stack_id == StackReleasePin.IDEAL_TARGET.value:
        stack_version = StackReleasePin.IDEAL_TARGET.value
    else:
        stack_version = f"{stack_id}@{scenario.stack_profile.track}"
    force_plan = solve_force_eplb_plan(
        hw_binding.arch_family, scenario.model_traits, par, scenario.spec.opt, num_experts=model.num_experts,
    )
    length_sync = solve_qwen4_exp_length_sync_for_scenario(
        model, hw_binding.arch_family, par, scenario.spec.opt, sp,
    )
    if length_sync.sparse_kv_offload_rejected_reason:
        raise ModelingError(length_sync.sparse_kv_offload_rejected_reason)
    dep_mode = _resolve_deployment_mode(scenario)
    deployment_role = "colocated" if dep_mode == modes.DeploymentRole.COLOCATED.value else dep_mode
    mega_ok = mc.effective_fused_mc2 in {2, 3} and "cann_ops_transformer" in runtime_env.installed_providers
    moe_recipe = "alltoall" if force_plan.enabled else ("mc2" if mc.effective_fused_mc2 > 0 else "alltoall")
    fused_level: Literal[0, 1, 2, 3] = (
        3 if mc.effective_fused_mc2 == 3 else 2 if mc.effective_fused_mc2 == 2 else 1 if mc.effective_fused_mc2 == 1 else 0
    )
    kernels_map: dict[str, JsonValue] = {"lowerings": {}}
    routing_map: dict[str, JsonValue] = {}
    pd_transfer_slot = _parse_pd_transfer_spec(scenario.serving.pd_kv_transfer, dep_mode)
    if pd_transfer_slot.present:
        tx = pd_transfer_slot.value
        kernels_map["pd_kv_transfer"] = {
            "mode": tx.mode,
            "protocol": tx.protocol or "",
            "transport_path": tx.transport_path or "",
            "release_policy": tx.release_policy,
        }
    has_moe = scenario.model_traits.is_moe
    is_raw_eager = not scenario.stack_profile.allows_optional_fusions or (track == modes.FeatureTrack.EAGER.value and not force_plan.enabled)
    is_capture_eager = cap.capture_mode == modes.CaptureMode.EAGER.value or is_raw_eager or track == modes.FeatureTrack.EAGER.value
    sp_explicit = is_set(scenario.spec.parallel.sp)
    fc1_explicit = is_set(scenario.spec.opt.flashcomm1)
    default_moe_sp = (
        has_moe
        and par.tp > 1
        and par.ep >= par.tp
        and par.ep % par.tp == 0
        and not is_raw_eager
        and track != modes.FeatureTrack.EAGER.value
        and stack_id != StackReleasePin.IDEAL_TARGET.value
        and (not sp_explicit or par.sp)
        and (not fc1_explicit or mc.flashcomm1_enabled)
    )
    if (par.sp or mc.flashcomm1_enabled or default_moe_sp) and par.tp > 1:
        sp_decl: dict[str, JsonValue] = dict(right_padded_sequence_parallel(enable_expert_parallel=has_moe))
        attns = {plan.attention for plan in model.layer_plans}
        has_unit_offset = _has_unit_offset(model)
        if (
            has_moe
            and attns == {modes.LayerAttention.GQA}
            and not has_unit_offset
            and not any(plan.q_output_gate or plan.indexer for plan in model.layer_plans)
        ):
            sp_decl["sp_scope"] = "moe_flashcomm1_only"
        kernels_map["sequence_parallel"] = sp_decl
    if force_plan.enabled:
        routing_map["policy"] = "balanced"
        kernels_map["force_eplb_source"] = {"kind": force_plan.kernel_source_kind, "global_bs": 0}
        if force_plan.native_protocol_kind:
            kernels_map["native_moe_protocol"] = {"kind": force_plan.native_protocol_kind, "global_bs": 0}
        if force_plan.token_partition_kind:
            kernels_map["moe_token_partition"] = {
                "kind": force_plan.token_partition_kind, "padding": "right_to_tp", "layer_scopes": ["body"],
            }
    sharding_overrides = RuntimeShardingOverrides(
        o_proj_tp_size=o_proj_tp, mlp_tp_size=mlp_tp, lmhead_tp_size=lmhead_tp, embed_tp_size=embed_tp,
        scoped_tp_config=Slot.of(actual_scoped_tp) if has_scoped_tp else EMPTY_SLOT,
        enable_flashcomm1=mc.flashcomm1_enabled,
        sp_enabled=Slot.of(par.sp) if sp_explicit else EMPTY_SLOT,
        force_eplb_mode=force_plan.mode, force_eplb_transport=force_plan.transport,
        moe_comm_mode=force_plan.transport if force_plan.enabled else mc.moe_comm_mode,
        enable_shared_expert_dp=par.shared_expert_dp,
        # Share the TP shard across local DP/PCP peers without changing runner I/O or capture.
        engram_dp_shared_memory=(
            scenario.weight_layout.engram_cpu_offload and par.dp * par.pcp > 1 and not is_qwen4_exp_ple(model.engram)
        ),
        enable_sfa_dcp_sharded_indexer=(
            Slot.of(mc.sfa_dcp_sharded_indexer)
            if is_set(scenario.spec.opt.sfa_dcp_sharded_indexer)
            else EMPTY_SLOT
        ),
        dcp_q_replicate=par.dcp_q_replicate, enable_pcp_o_proj_weight_sharding=par.pcp_o_proj_weight_sharding,
        sfa_dcp_force_tmajor_restore=par.sfa_dcp_force_tmajor_restore,
    )
    rewrite_classes = frozenset(
        _VALID_REWRITE_CLASSES[c] for c in scenario.stack_profile.allowed_rewrite_classes if c in _VALID_REWRITE_CLASSES
    ) or frozenset({"shipping"})
    rewrite_tracks = tuple(
        _VALID_REWRITE_TRACKS[t] for t in scenario.stack_profile.allowed_rewrite_tracks if t in _VALID_REWRITE_TRACKS
    )
    opt_mode: OptimizationMode = (
        "modeling"
        if (
            stack_id == StackReleasePin.IDEAL_TARGET.value or scenario.spec.admission_tier == modes.AdmissionTier.COUNTERFACTUAL_HYPOTHESIS.value
            or any(c != modes.FeatureTrack.SHIPPING.value for c in rewrite_classes) or any(t != modes.RewriteTrack.CONFIG.value for t in rewrite_tracks)
        )
        else "simulation"
    )
    spine_contract: Slot[SingleSpineContractReceipt] = (
        Slot.of(
            SingleSpineContractReceipt(
                stack_id=stack_id,
                stack_track=track,
                deployment_mode=dep_mode,
                requested_options=SpineRequestedOptions(scoped_tp_config=Slot.of(requested_scoped_tp)),
            )
        )
        if has_scoped_tp
        else EMPTY_SLOT
    )
    software = Software(
        max_num_batched_tokens=scenario.capacity.max_num_batched_tokens,
        max_num_seqs=scenario.capacity.max_num_seqs, max_model_len=scenario.capacity.max_model_len,
        kv_block_size=scenario.block_geometry.allocator_block_size,
        gpu_memory_utilization=scenario.capacity.gpu_memory_utilization, parallel=schema_parallel,
        engram_cpu_offload=scenario.weight_layout.engram_cpu_offload,
        async_scheduling=resolve_or(scenario.spec.workload.async_scheduling, False),
        prefix_cache_mode=modes.PrefixCache.SHARED.value if scenario.serving.prefix_cache else modes.PrefixCache.PRIVATE.value,
        pp_layer_partition=Slot.of(par.pp_layer_partition) if par.pp > 1 else EMPTY_SLOT,
        graph_mode="none" if is_capture_eager else "auto", graph_capture_mode="none" if is_capture_eager else rt_cap_mode,
        enable_torch_compile=False if is_capture_eager else cap.torch_compile,
        enable_npugraph_ex=False if is_capture_eager else cap.npugraph_ex,
        graph_capture_keys=() if is_capture_eager else cap.decode_capture_buckets,
        piecewise_capture_keys=() if is_capture_eager else cap.piecewise_capture_buckets,
        multistream_overlap_shared_expert=mc.multistream_shared_expert, moe_recipe=moe_recipe,
        mtp_acceptance_length=Slot.of(sp.expected_acceptance_length), recover_ssm=sp.recover_ssm,
        stack_impl=stack_id, stack_version=stack_version, kernels=kernels_map, routing=routing_map,
        attention_policy=_gdn_prefill_policy(scenario, model, runtime_env, raw_eager=is_raw_eager),
        submission={"device_only": False, "framework_dispatch_ms": 0.0},
        kv_block_size_defaulted=not is_set(scenario.spec.workload.block_size),
        resolved_moe_comm=Slot.of(ResolvedMoeComm(fused_level, mega_ok)), environment=Slot.of(runtime_env),
        stack_context=RuntimeStackContext(
            stack_id=stack_id, feature_track=track, stack_track=track, deployment_role=deployment_role,
            target_arch=hw_binding.arch_family, hardware_sku=hw_binding.sku, raw_eager=is_raw_eager,
            captured_execution_mode="NONE" if is_capture_eager else captured_exec_mode,
            model_runner_v2=Slot.of(False), optimization_mode=opt_mode,
        ),
        admission=RuntimeAdmissionPolicy(
            stage_e_admission_mode=stage_e_mode_str,
            model_checkpoint_fingerprint=compute_model_checkpoint_fingerprint(model),
        ),
        speculative_input=_resolve_speculative_input(scenario), sharding_overrides=sharding_overrides,
        spine_contract=spine_contract,
    )
    workload = _build_default_workload(scenario)
    checkpoint = scenario_checkpoint(model, scenario.quant, has_indexer=scenario.model_traits.has_dsa_indexer)
    stack_options = _build_stack_options(
        scenario, track, force_plan=force_plan, length_sync=length_sync, stack_version=stack_version,
    )
    quant_plan = resolve_quant_plan(
        model, checkpoint, software, stack_id=stack_id, role=deployment_role,
        phase="decode", index_kernel_block_size=scenario.block_geometry.kernel_block_size,
    )
    lowering_plan = StackLoweringPlan(
        stack_id=stack_id, track=track, allowed_rewrite_classes=rewrite_classes, allowed_rewrite_tracks=rewrite_tracks,
        scheduling=SchedulingContract(pd_kv_transfer=pd_transfer_slot),
    )
    is_diffusion = model.domain == modes.ModelDomain.DIFFUSION.value or scenario.stack_profile.supported_domains == frozenset({"diffusion"})
    domain: WorkloadDomain = "diffusion" if is_diffusion else "llm"
    work_unit: WorkUnitKind = "denoise_timestep" if is_diffusion else "prefill_decode_step"
    ready_state: Slot[ReadyStateAssumption] = (
        Slot.of(ReadyStateAssumption(
            source="pre_populated_hbm", context_tokens=resolve_or(scenario.spec.workload.prompt_tokens, 1024), layout="ND",
        ))
        if dep_mode == modes.DeploymentRole.PD_DECODE.value else EMPTY_SLOT
    )
    spec_policy: Slot[SpeculativeWorkloadPolicy] = (
        Slot.of(SpeculativeWorkloadPolicy.create(spec_method=sp.method, num_speculative_tokens=sp.proposal_tokens))
        if sp.method != modes.Speculator.NONE.value and sp.proposal_tokens > 0 else EMPTY_SLOT
    )
    contract_devices = max(2, hw_binding.num_devices) if dep_mode == modes.DeploymentRole.PD_DISAGGREGATED.value else hw_binding.num_devices
    scenario_contract = ScenarioContract(
        deployment_mode=dep_mode, deployment_mode_origin="serving_pool", workload_domain=domain,
        work_unit_kind=work_unit, model=model, checkpoint=checkpoint, stack_id=stack_id, stack_track=track,
        stack_options=stack_options, quant_plan=quant_plan, lowering_plan=lowering_plan, hardware=hardware,
        primitive_table_digest=scenario.effective_table_sha256, optimization_mode=opt_mode,
        limits=ConcurrencyLimits(
            runtime_max_num_seqs=Slot.of(scenario.capacity.max_num_seqs),
            runtime_max_num_seqs_origin="resolved_scenario",
        ),
        workload=Slot.of(workload), num_devices=Slot.of(contract_devices),
        allow_solver_pd_split=(dep_mode == modes.DeploymentRole.PD_DISAGGREGATED.value),
        ready_state=ready_state,
        pd_transfer=pd_transfer_slot if dep_mode == modes.DeploymentRole.PD_DISAGGREGATED.value else EMPTY_SLOT,
        speculative_policy=spec_policy, parallel=Slot.of(schema_parallel),
    )
    return Deployment(scenario_contract, software)


_deployment_for: Callable[[IdentityKey[ResolvedScenario]], Deployment] = lru_cache(maxsize=16)(_build_deployment)


def deployment_primitives(scenario: ResolvedScenario) -> PrimitiveTable:
    """Select the physical table for analytical transfers without rebuilding a request."""
    primitive_table = scenario.hardware.primitive_table
    parent_sku = ANALYTICAL_TRANSFER_SOURCES.get(scenario.hardware.sku)
    if (
        parent_sku is not None
        and not primitive_table.provenance.calibrated
        and primitive_table.sku == scenario.hardware.sku
    ):
        primitive_table = load_primitives(parent_sku)
    return primitive_table


def read_case_contract(case: Case, request: StepRequest) -> ScenarioContract:
    """Decode standalone Case input once at the entry to physical compilation."""
    model, hardware, rt = case.model, case.machine, case.runtime
    sc = rt.stack_context
    stack_id = _canonical_backend_stack_id(sc.stack_id or rt.stack_impl or DEFAULT_STACK_ID)
    raw_track = sc.stack_track or sc.feature_track
    track: StackTrack = "eager" if (sc.raw_eager or raw_track == modes.FeatureTrack.EAGER) else ("proposed" if raw_track == modes.FeatureTrack.PROPOSED else ("target" if raw_track == modes.FeatureTrack.TARGET else "shipping"))
    raw_role = sc.deployment_role
    dep_mode: DeploymentMode = (
        "pd_prefill" if (raw_role in {modes.ExecutionPhase.PREFILL, modes.DeploymentRole.PD_PREFILL} or (raw_role == modes.DeploymentRole.PD_DISAGGREGATED and request.phase == modes.ExecutionPhase.PREFILL.value))
        else ("pd_decode" if (raw_role in {modes.ExecutionPhase.DECODE, modes.DeploymentRole.PD_DECODE} or raw_role == modes.DeploymentRole.PD_DISAGGREGATED) else "colocated")
    )
    checkpoint = case_checkpoint(model)
    quant_plan = resolve_quant_plan(
        model, checkpoint, rt, stack_id=stack_id, role=dep_mode,
        phase="prefill" if request.phase == modes.ExecutionPhase.PREFILL.value else "decode",
        index_kernel_block_size=DEFAULT_INDEX_KERNEL_BLOCK_SIZE,
    )
    default_mode = modes.SolveMode.MODELING if stack_id == StackReleasePin.IDEAL_TARGET.value else modes.SolveMode.SIMULATION
    opt_mode: OptimizationMode = modes.SolveMode(sc.optimization_mode).value if sc.optimization_mode else default_mode.value
    lowering_plan = StackLoweringPlan(stack_id=stack_id, track=track, scheduling=SchedulingContract(pd_kv_transfer=_pd_transfer_from_kernels(rt.kernels)))
    req_mech: dict[str, StackValue] = {}
    default_rev = StackReleasePin.IDEAL_TARGET.value if stack_id == StackReleasePin.IDEAL_TARGET.value else f"{stack_id}@{track}"
    eff_mech: dict[str, StackValue] = {"stack_revision": rt.stack_version or default_rev}
    if model.engram.present:
        eff_mech["engram_cpu_offload"] = rt.engram_cpu_offload
    if "sequence_parallel" in rt.kernels or rt.sharding_overrides.enable_flashcomm1:
        req_mech["sp"] = eff_mech["sp"] = True
        eff_mech["enable_flashcomm1"] = rt.sharding_overrides.enable_flashcomm1
    if rt.multistream_overlap_shared_expert:
        req_mech["multistream_overlap_shared_expert"] = eff_mech["multistream_overlap_shared_expert"] = True
    if rt.resolved_moe_comm.present:
        req_mech["enable_fused_mc2"] = eff_mech["enable_fused_mc2"] = rt.resolved_moe_comm.value.enable_fused_mc2
    stack_options = ResolvedStackOptions(stack_id=stack_id, track=track, requested_mechanisms=tuple(sorted(req_mech.items())), effective_mechanisms=tuple(sorted(eff_mech.items())))
    domain: WorkloadDomain = "diffusion" if model.domain == modes.ModelDomain.DIFFUSION.value else "llm"
    work_unit: WorkUnitKind = "denoise_timestep" if domain == modes.ModelDomain.DIFFUSION.value else "prefill_decode_step"
    ready_state: Slot[ReadyStateAssumption] = Slot.of(ReadyStateAssumption(source="pre_populated_hbm", context_tokens=max(1, request.context or 1024), layout="ND")) if dep_mode == modes.DeploymentRole.PD_DECODE.value else EMPTY_SLOT
    spec_in = rt.speculative_input
    spec_policy: Slot[SpeculativeWorkloadPolicy] = Slot.of(SpeculativeWorkloadPolicy.create(spec_method=spec_in.spec_method, num_speculative_tokens=spec_in.num_speculative_tokens)) if (spec_in.spec_method and spec_in.num_speculative_tokens > 0) else EMPTY_SLOT
    scenario_contract = ScenarioContract(
        deployment_mode=dep_mode, deployment_mode_origin="serving_pool", workload_domain=domain, work_unit_kind=work_unit,
        model=model, checkpoint=checkpoint, stack_id=stack_id, stack_track=track, stack_options=stack_options,
        quant_plan=quant_plan, lowering_plan=lowering_plan, hardware=hardware, primitive_table_digest="", optimization_mode=opt_mode,
        limits=ConcurrencyLimits(runtime_max_num_seqs=Slot.of(rt.max_num_seqs), runtime_max_num_seqs_origin="case_runtime"),
        workload=Slot.of(case.workload), num_devices=Slot.of(max(1, len(hardware.dies))),
        ready_state=ready_state, speculative_policy=spec_policy, parallel=Slot.of(rt.parallel),
    )
    return scenario_contract
