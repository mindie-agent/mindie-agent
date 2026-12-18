# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Read a typed Case at the deployment boundary while preserving explicit replica placement."""
from __future__ import annotations

from typing import Literal

from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.resolve.scenario import resolve_bound_scenario
from mindie_agent.sim.resolve.step import ResolvedStep, resolve_step
from mindie_agent.sim.schema.runtime_contracts import Case
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.spec.overrides import UNSET, Maybe
from mindie_agent.sim.spec.types import (
    AdmissionTier,
    DecodeRequest,
    DenoiseRequest,
    FeatureTrackKind,
    GraphCaptureMode,
    HardwareTarget,
    MoeCommModeKind,
    OptimizationSpec,
    PrefillRequest,
    RuntimeEnv,
    SimulationSpec,
    SpeculationSpec,
    StepWorkloadRequest,
)
from mindie_agent.sim.spec.types import ParallelSpec as SpecParallelSpec
from mindie_agent.sim.spec.types import WorkloadSpec as SpecWorkloadSpec

from . import modes


def case_request_to_resolved_step(case: Case, request: StepRequest) -> ResolvedStep:
    """Convert a typed backend ``(Case, StepRequest)`` into a clean-sheet ``ResolvedStep``."""
    par = case.runtime.parallel
    dcp = par.dcp if par.dcp > 1 else par.cp
    sku, num_devices = case.machine.sku or case.machine.name, max(1, len(case.machine.dies))
    quant_val: Maybe[str] = UNSET if case.model.quant.present else (case.model.quantization or UNSET)
    kv_dt: Maybe[str] = case.model.quant.value.kv_dtype if case.model.quant.present and case.model.quant.value.kv_dtype else UNSET
    raw_cap = case.runtime.graph_capture_mode
    cap_mode: GraphCaptureMode | None = (
        "eager" if (case.runtime.stack_context.raw_eager or raw_cap == modes.CaptureMode.NONE)
        else "piecewise" if raw_cap == modes.CaptureMode.PIECEWISE
        else "full_and_piecewise" if raw_cap == modes.CaptureMode.FULL_AND_PIECEWISE
        else "full" if raw_cap == modes.CaptureMode.FULL else None
    )
    is_cert = (
        request.admission_mode is SimulationAdmissionMode.CERTIFIED_SHIPPING
        and case.runtime.admission.stage_e_admission_mode == SimulationAdmissionMode.CERTIFIED_SHIPPING.value
    )
    tier: AdmissionTier = "certified_shipping" if is_cert else "structural_probe"
    role_raw = case.runtime.stack_context.deployment_role
    role: Literal["colocated", "pd_prefill", "pd_decode"] = (
        "pd_prefill" if role_raw in {modes.ExecutionPhase.PREFILL, modes.DeploymentRole.PD_PREFILL}
        else "pd_decode" if role_raw in {modes.ExecutionPhase.DECODE, modes.DeploymentRole.PD_DECODE} else "colocated"
    )
    views = tuple(v for _, vs in request.requests_by_replica for v in vs) if request.requests_by_replica else request.requests
    seqs = len(views) if views else (request.sequences if isinstance(request.sequences, int) else sum(request.sequences))
    bs = max(1, seqs)
    req_tokens = max((v.q_len for v in views), default=max(1, request.tokens))
    req_ctx = max((v.context for v in views), default=max(0, request.context))
    prompt_len = max(1, req_tokens + req_ctx if request.phase == modes.ExecutionPhase.PREFILL.value else req_ctx)
    sp_on = "sequence_parallel" in case.runtime.kernels or case.runtime.sharding_overrides.enable_flashcomm1
    req_opts = case.runtime.spine_contract.value.requested_options if case.runtime.spine_contract.present else None
    sh = case.runtime.sharding_overrides
    env_decl = case.runtime.environment_declaration
    raw_track = case.runtime.stack_context.feature_track.strip().lower()
    track_opt: Maybe[FeatureTrackKind] = (
        "eager" if raw_track == modes.FeatureTrack.EAGER
        else "shipping" if raw_track == modes.FeatureTrack.SHIPPING
        else "proposed" if raw_track == modes.FeatureTrack.PROPOSED
        else "target" if raw_track == modes.FeatureTrack.TARGET
        else UNSET
    )
    fused_mc2_opt: Maybe[int] = (
        req_opts.enable_fused_mc2.value
        if (req_opts is not None and req_opts.enable_fused_mc2.present)
        else case.runtime.resolved_moe_comm.value.enable_fused_mc2
        if case.runtime.resolved_moe_comm.present
        else UNSET
    )
    raw_comm = ((req_opts.moe_comm_mode if req_opts is not None else "") or sh.moe_comm_mode).strip().lower()
    comm_opt: Maybe[MoeCommModeKind] = (
        "auto" if raw_comm in {modes.Communication.AUTO, modes.Communication.DYNAMIC}
        else "allgather" if raw_comm == modes.Communication.ALLGATHER
        else "alltoall" if raw_comm == modes.Communication.ALLTOALL
        else "alltoallv" if raw_comm == modes.Communication.ALLTOALLV
        else "ep_alltoall" if raw_comm == modes.Communication.EP_ALLTOALL
        else "mc2" if raw_comm == modes.Communication.MC2
        else UNSET
    )
    force_eplb_opt: Maybe[bool] = (
        req_opts.enable_force_eplb.value
        if (req_opts is not None and req_opts.enable_force_eplb.present)
        else True
        if sh.force_eplb_mode and sh.force_eplb_mode != modes.EplbMode.OFF.value
        else UNSET
    )
    shared_dp_opt: Maybe[bool] = (
        req_opts.enable_shared_expert_dp.value
        if (req_opts is not None and req_opts.enable_shared_expert_dp.present)
        else True
        if sh.enable_shared_expert_dp
        else UNSET
    )
    providers_opt: Maybe[frozenset[str]] = (
        frozenset(env_decl.installed_providers)
        if (env_decl.installed_providers_declared or env_decl.installed_providers)
        else UNSET
    )
    provider_ev_opt: Maybe[tuple[tuple[str, str], ...]] = (
        tuple((k, str(v)) for k, v in env_decl.packages.provider_evidence)
        if env_decl.packages.provider_evidence
        else UNSET
    )
    sk_opt: Maybe[bool] = (
        req_opts.enable_super_kernel.value
        if (req_opts is not None and req_opts.enable_super_kernel.present)
        else UNSET
    )
    sp_in = case.runtime.speculative_input
    sp_prop = sp_in.declared_proposal_tokens.value_or(0)
    sp_method = sp_in.spec_method.strip()
    if (sp_method and sp_method.lower() != modes.Speculator.NONE) or sp_prop > 0:
        acc_val: Maybe[float] = (
            sp_in.draft_accept_tokens.value
            if sp_in.draft_accept_tokens.present
            else case.runtime.mtp_acceptance_length.value
            if case.runtime.mtp_acceptance_length.present
            else UNSET
        )
        spec_opt = SpeculationSpec(
            method=sp_method if (sp_method and sp_method.lower() != modes.Speculator.NONE) else "mtp",
            draft_model=sp_in.draft_model_key or sp_in.draft_model_name or UNSET,
            proposal_tokens=sp_prop if sp_prop > 0 else UNSET,
            acceptance_length=acc_val,
            draft_max_model_len=sp_in.draft_max_model_len if sp_in.draft_max_model_len > 0 else UNSET,
            draft_enforce_eager=sp_in.draft_enforce_eager.value if sp_in.draft_enforce_eager.present else UNSET,
            recover_ssm=True if (sp_in.async_recover_ssm_commit or sp_in.recover_ssm_readiness) else UNSET,
            allow_synthetic_gqa_draft=True if sp_in.allow_synthetic_gqa_draft else UNSET,
        )
    else:
        spec_opt = SpeculationSpec()
    spec = SimulationSpec(
        model=case.model.name, hardware=HardwareTarget(
            sku=sku, num_devices=num_devices, ranks_per_node=case.machine.ranks_per_node if case.model.engram.present else UNSET,
        ),
        parallel=SpecParallelSpec(
            tp=par.tp, dp=par.dp, ep=par.ep, pp=par.pp, pcp=par.pcp, dcp=dcp,
            sp=True if sp_on else UNSET, shared_expert_dp=shared_dp_opt,
            dcp_q_replicate=sh.dcp_q_replicate, pcp_o_proj_weight_sharding=sh.enable_pcp_o_proj_weight_sharding,
            pp_layer_partition=case.runtime.pp_layer_partition.value if case.runtime.pp_layer_partition.present else UNSET,
        ),
        env=RuntimeEnv(
            stack=case.runtime.stack_impl or UNSET, stack_pin=case.runtime.stack_version or UNSET,
            installed_providers=providers_opt, provider_evidence=provider_ev_opt,
        ),
        opt=OptimizationSpec(
            quant=quant_val, kv_cache_dtype=kv_dt, graph_capture=cap_mode if cap_mode is not None else UNSET,
            torch_compile=case.runtime.enable_torch_compile, npugraph_ex=case.runtime.enable_npugraph_ex,
            enable_super_kernel=sk_opt, fused_mc2=fused_mc2_opt, force_eplb=force_eplb_opt, moe_comm_mode=comm_opt,
            multistream_shared_expert=case.runtime.multistream_overlap_shared_expert, feature_track=track_opt,
            engram_cpu_offload=case.runtime.engram_cpu_offload if case.model.engram.present else UNSET,
            sfa_dcp_sharded_indexer=(
                sh.enable_sfa_dcp_sharded_indexer.value if sh.enable_sfa_dcp_sharded_indexer.present else UNSET
            ),
        ),
        speculation=spec_opt,
        workload=SpecWorkloadSpec(prompt_tokens=prompt_len, concurrency=bs, role=role, max_num_seqs=max(bs, case.runtime.max_num_seqs), max_num_batched_tokens=max(prompt_len * bs, case.runtime.max_num_batched_tokens), max_model_len=max(prompt_len + req_tokens + 64, case.runtime.max_model_len), block_size=case.runtime.kv_block_size if not case.runtime.kv_block_size_defaulted else UNSET),
        admission_tier=tier,
    )
    scenario = resolve_bound_scenario(
        spec, case.model, sfa_dcp_force_tmajor_restore=sh.sfa_dcp_force_tmajor_restore,
    )
    prefill_len = max((v.q_len for v in views if v.phase == modes.ExecutionPhase.PREFILL), default=max(1, req_tokens))
    prefill_ctx = max((v.context for v in views if v.phase == modes.ExecutionPhase.PREFILL), default=max(0, request.context))
    wreq: StepWorkloadRequest
    if request.phase == modes.ExecutionPhase.PREFILL.value:
        wreq = PrefillRequest(
            bs=bs, prompt_len=prefill_len + prefill_ctx, prefix_len=prefill_ctx,
            request_views=views,
        )
    elif request.phase == modes.ExecutionPhase.DENOISE_STEP.value:
        wreq = DenoiseRequest(bs=bs, latent_tokens=max(1, req_tokens), request_views=views)
    else:
        wreq = DecodeRequest(bs=bs, ctx=max(1, req_ctx), request_views=views)
    return resolve_step(
        scenario, wreq, state_version=request.state_version, placement=request.requests_by_replica,
    )
