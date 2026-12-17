# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Clean-sheet spec/resolve/frontend step harness for ``tests/sim/**``.

[Role] Provide typed test-only helpers that compose a ``SimulationSpec`` through
  ``resolve_scenario`` / ``resolve_step`` / ``admit_and_compile_step`` /
  ``CanonicalOriginSpine`` / ``project_origin_step`` without legacy ``compose``
  or ``public`` modules.
[Invariants] Zero mock Engines, zero fake timings, zero legacy imports; all
  execution flows through real frontend compilation and real ``Engine`` replay.
[Timeouts & Locks] Pure in-memory resolution and bounded LRU memo; no locks.
[Side-Effect Policy] Read-only against catalog/primitive assets.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import replace
from threading import Lock

from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.catalog import load_model
from mindie_agent.sim.frontend import (
    FrontendCompiledStep,
    admit_and_compile_step,
    compile_logical_step,
)
from mindie_agent.sim.hub.spine import (
    CanonicalOriginSpine,
    OriginTransportProjection,
    ResolvedStepEnvironment,
    project_origin_step,
    project_origin_transport,
)
from mindie_agent.sim.ir.conservation import (
    VerifiedLogicalProgram,
    admit_logical_graph,
    derive_directed_port_edges,
)
from mindie_agent.sim.ir.logical_graph import LogicalModelGraph
from mindie_agent.sim.ir.origin_receipt import EvaluatedKernelReceipt, EvaluatedOriginReceipt
from mindie_agent.sim.ir.physical_plan import PhysicalKernelPlan
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.runtime.exposed_clocks import (
    AdditiveClocks,
    ClockInterval,
    ExposedClocks,
)
from mindie_agent.sim.primitives.schema import PrimitiveTable
from mindie_agent.sim.resolve import ResolvedScenario, ResolvedStep, resolve_scenario, resolve_step
from mindie_agent.sim.resolve.deployment import deployment_primitives, resolve_deployment
from mindie_agent.sim.schema.report import NS_PER_US
from mindie_agent.sim.schema.runtime_contracts import Case
from mindie_agent.sim.schema.step import OriginStepEvaluation, ReplayOptions, StepRequest
from mindie_agent.sim.schema.workload import RequestView
from mindie_agent.sim.spec import (
    UNSET,
    DecodeRequest,
    DenoiseRequest,
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    PrefillRequest,
    RuntimeEnv,
    SimulationSpec,
    SpeculationSpec,
    StepWorkloadRequest,
    VerifyRequest,
    WorkloadSpec,
)
from mindie_agent.sim.spec.overrides import Maybe, UnsetType
from mindie_agent.sim.spec.types import (
    AdmissionTier,
    FeatureTrackKind,
    GraphCaptureMode,
    MoeCommModeKind,
    SpeculationMethod,
    WorkloadRole,
)


def readmit_capture_projection(compiled: FrontendCompiledStep) -> VerifiedLogicalProgram:
    """Exercise explicit graph changes using replay declarations from the independent physical plan."""
    before = compiled.verified_program
    before.verify_self_consistency()
    declarations = dict(compiled.physical_plan.capture_declarations)
    ranks = tuple((rank, tuple(
        replace(node, capture=Slot.of(declarations[rank, node.op_id])) for node in nodes
    )) for rank, nodes in before.graph.nodes_by_rank)
    graph = replace(before.graph, nodes_by_rank=ranks)
    return admit_logical_graph(
        graph, before.ledger, port_edges=derive_directed_port_edges(graph),
        root_op_ids=before.admitted_root_op_ids, materialized_boundary=before.materialized_boundary,
    )


_CAPTURE_MAP: dict[str, GraphCaptureMode] = {
    "none": "eager",
    "eager": "eager",
    "piecewise": "piecewise",
    "full": "full",
    "full_decode_only": "full_decode_only",
    "full_and_piecewise": "full_and_piecewise",
}

_ROLE_MAP: dict[str, WorkloadRole] = {
    "colocated": "colocated",
    "unified": "unified",
    "prefill": "prefill",
    "decode": "decode",
    "pd_prefill": "pd_prefill",
    "pd_decode": "pd_decode",
    "pd_disaggregated": "pd_disaggregated",
    "diffusion": "diffusion",
}

_MOE_COMM_MAP: dict[str, MoeCommModeKind] = {
    "auto": "auto",
    "allgather": "allgather",
    "alltoall": "alltoall",
    "alltoallv": "alltoallv",
    "mc2": "mc2",
    "dynamic": "dynamic",
    "ep_alltoall": "ep_alltoall",
}

_SPEC_METHOD_MAP: dict[str, SpeculationMethod] = {
    "none": "none",
    "mtp": "mtp",
    "eagle": "eagle",
    "eagle3": "eagle3",
    "dflash": "dflash",
    "dflash2": "dflash2",
    "dspark": "dspark",
    "ngram": "ngram",
    "draft_model": "draft_model",
}

_TRACK_MAP: dict[str, FeatureTrackKind] = {
    "eager": "eager",
    "shipping": "shipping",
    "proposed": "proposed",
    "target": "target",
}

_CACHE_LOCK = Lock()
_SCENARIO_CACHE: deque[tuple[Case, SimulationSpec, ResolvedScenario]] = deque(maxlen=128)
_COMPILED_STEP_CACHE: deque[
    tuple[Case, StepRequest, FrontendCompiledStep, OriginTransportProjection]
] = deque(maxlen=32)


def _admission_tier(raw: object) -> AdmissionTier:
    if isinstance(raw, SimulationAdmissionMode):
        return "certified_shipping" if raw is SimulationAdmissionMode.CERTIFIED_SHIPPING else "structural_probe"
    if isinstance(raw, str):
        if raw == "certified_shipping":
            return "certified_shipping"
        if raw == "counterfactual_hypothesis":
            return "counterfactual_hypothesis"
        return "structural_probe"
    return "structural_probe"


def _maybe_int(opts: Mapping[str, object], key: str) -> Maybe[int]:
    val = opts.get(key)
    if val is None or isinstance(val, UnsetType):
        return UNSET
    assert isinstance(val, int) and not isinstance(val, bool)
    return val


def _maybe_bool(opts: Mapping[str, object], key: str) -> Maybe[bool]:
    val = opts.get(key)
    if val is None or isinstance(val, UnsetType):
        return UNSET
    assert isinstance(val, bool)
    return val


def _maybe_float(opts: Mapping[str, object], key: str) -> Maybe[float]:
    val = opts.get(key)
    if val is None or isinstance(val, UnsetType):
        return UNSET
    assert isinstance(val, (int, float)) and not isinstance(val, bool)
    return float(val)


def _maybe_str(opts: Mapping[str, object], key: str) -> Maybe[str]:
    val = opts.get(key)
    if val is None or isinstance(val, UnsetType):
        return UNSET
    assert isinstance(val, str) and val
    return val


def build_clean_spec(
    model: str,
    sku: str,
    *,
    options: Mapping[str, object] | None = None,
    **kwargs: object,
) -> SimulationSpec:
    """Build a canonical L0 ``SimulationSpec`` from clean test parameters."""
    opts: dict[str, object] = {}
    if options is not None:
        opts.update(options)
    opts.update(kwargs)

    tp = opts.get("tp")
    dp = opts.get("dp")
    ep = opts.get("ep")
    pp = opts.get("pp")
    pcp = opts.get("pcp")
    tp_i = tp if isinstance(tp, int) else 1
    dp_i = dp if isinstance(dp, int) else 1
    ep_i = ep if isinstance(ep, int) else 1
    pp_i = pp if isinstance(pp, int) else 1
    pcp_i = pcp if isinstance(pcp, int) else 1
    num_dev_raw = opts.get("num_devices")
    num_devices = (
        num_dev_raw
        if isinstance(num_dev_raw, int)
        else max(tp_i * dp_i * pp_i * pcp_i, ep_i * pp_i, 1)
    )

    scoped_raw = opts.get("scoped_tp_config", opts.get("scoped_tp"))
    scoped_tp: Maybe[tuple[tuple[str, int], ...]] = UNSET
    if isinstance(scoped_raw, Mapping) and scoped_raw:
        scoped_tp = tuple(sorted((str(k), int(v)) for k, v in scoped_raw.items()))
    elif isinstance(scoped_raw, Sequence) and not isinstance(scoped_raw, str) and scoped_raw:
        scoped_tp = tuple(sorted((str(k), int(v)) for k, v in scoped_raw))

    pp_part_raw = opts.get("pp_layer_partition")
    pp_part: Maybe[tuple[int, ...]] = (
        tuple(int(x) for x in pp_part_raw)
        if isinstance(pp_part_raw, Sequence) and not isinstance(pp_part_raw, str) and pp_part_raw
        else UNSET
    )

    parallel = ParallelSpec(
        tp=_maybe_int(opts, "tp"),
        dp=_maybe_int(opts, "dp"),
        ep=_maybe_int(opts, "ep"),
        pp=_maybe_int(opts, "pp"),
        pcp=_maybe_int(opts, "pcp"),
        dcp=_maybe_int(opts, "dcp"),
        sp=_maybe_bool(opts, "sp"),
        pp_layer_partition=pp_part,
        scoped_tp=scoped_tp,
        shared_expert_dp=_maybe_bool(opts, "enable_shared_expert_dp")
        if "enable_shared_expert_dp" in opts
        else _maybe_bool(opts, "shared_expert_dp"),
    )

    stack_raw = opts.get("runtime_stack", opts.get("stack"))
    stack_pin_raw = opts.get("stack_version", opts.get("stack_pin"))
    providers_raw = opts.get("installed_providers")
    providers: Maybe[frozenset[str]] = (
        frozenset(str(p) for p in providers_raw)
        if isinstance(providers_raw, (set, frozenset, list, tuple))
        else UNSET
    )
    env = RuntimeEnv(
        stack=str(stack_raw) if isinstance(stack_raw, str) and stack_raw else UNSET,
        stack_pin=str(stack_pin_raw) if isinstance(stack_pin_raw, str) and stack_pin_raw else UNSET,
        installed_providers=providers,
    )

    raw_eager = opts.get("raw_eager") is True
    cap_raw = opts.get("graph_capture_mode", opts.get("graph_capture"))
    graph_capture: Maybe[GraphCaptureMode]
    if raw_eager:
        graph_capture = "eager"
    elif isinstance(cap_raw, str) and cap_raw in _CAPTURE_MAP:
        graph_capture = _CAPTURE_MAP[cap_raw]
    elif opts.get("va_recommended") is False:
        graph_capture = "eager"
    else:
        graph_capture = UNSET

    moe_raw = opts.get("moe_comm_mode")
    moe_comm: Maybe[MoeCommModeKind] = (
        _MOE_COMM_MAP[moe_raw] if isinstance(moe_raw, str) and moe_raw in _MOE_COMM_MAP else UNSET
    )
    fused_mc2_raw = opts.get("enable_fused_mc2", opts.get("fused_mc2"))
    fused_mc2: Maybe[int] = UNSET
    if isinstance(fused_mc2_raw, bool):
        fused_mc2 = 1 if fused_mc2_raw else 0
    elif isinstance(fused_mc2_raw, int):
        fused_mc2 = fused_mc2_raw

    sparse_off_raw = opts.get("sparse_kv_offload")
    sparse_offload: Maybe[bool] = (
        bool(sparse_off_raw) if sparse_off_raw is not None and not isinstance(sparse_off_raw, UnsetType) else UNSET
    )

    track_raw = opts.get("feature_track", opts.get("target_track"))
    feature_track: Maybe[FeatureTrackKind] = (
        _TRACK_MAP[track_raw] if isinstance(track_raw, str) and track_raw in _TRACK_MAP else UNSET
    )

    opt = OptimizationSpec(
        quant=_maybe_str(opts, "quant"),
        kv_cache_dtype=_maybe_str(opts, "kv_cache_dtype"),
        indexer_kv_dtype=_maybe_str(opts, "indexer_kv_dtype"),
        graph_capture=graph_capture,
        npugraph_ex=_maybe_bool(opts, "enable_npugraph_ex")
        if "enable_npugraph_ex" in opts
        else _maybe_bool(opts, "npugraph_ex"),
        flashcomm1=_maybe_bool(opts, "enable_flashcomm1")
        if "enable_flashcomm1" in opts
        else _maybe_bool(opts, "flashcomm1"),
        fused_mc2=fused_mc2,
        force_eplb=_maybe_bool(opts, "enable_force_eplb")
        if "enable_force_eplb" in opts
        else _maybe_bool(opts, "force_eplb"),
        multistream_shared_expert=_maybe_bool(opts, "multistream_overlap_shared_expert")
        if "multistream_overlap_shared_expert" in opts
        else _maybe_bool(opts, "multistream_shared_expert"),
        moe_comm_mode=moe_comm,
        sparse_kv_offload=sparse_offload,
        feature_track=feature_track,
    )

    spec_method_raw = opts.get("spec_method")
    mtp_prop = _maybe_int(opts, "mtp_proposal_tokens")
    if spec_method_raw is None and not isinstance(mtp_prop, UnsetType) and mtp_prop > 0:
        spec_method_raw = "mtp"
    spec_method: Maybe[SpeculationMethod] = (
        _SPEC_METHOD_MAP[spec_method_raw]
        if isinstance(spec_method_raw, str) and spec_method_raw in _SPEC_METHOD_MAP
        else UNSET
    )
    speculation = SpeculationSpec(
        method=spec_method,
        draft_model=_maybe_str(opts, "draft_model"),
        proposal_tokens=mtp_prop,
        acceptance_length=_maybe_float(opts, "mtp_acceptance_length"),
    )

    role_raw = opts.get("role", opts.get("deployment_mode", opts.get("deployment")))
    role: Maybe[WorkloadRole] = (
        _ROLE_MAP[role_raw] if isinstance(role_raw, str) and role_raw in _ROLE_MAP else UNSET
    )
    pd_raw = opts.get("pd_kv_transfer")
    pd_kv: Maybe[str] = UNSET
    if isinstance(pd_raw, str) and pd_raw:
        pd_kv = pd_raw
    elif isinstance(pd_raw, Mapping) and pd_raw:
        proto = pd_raw.get("protocol") or pd_raw.get("kv_connector") or "rdma"
        pd_kv = str(proto)

    prompt_toks = _maybe_int(opts, "prompt_tokens")
    output_toks = _maybe_int(opts, "output_tokens")
    max_len = _maybe_int(opts, "max_model_len")
    if not isinstance(max_len, UnsetType):
        if isinstance(prompt_toks, UnsetType) and isinstance(output_toks, UnsetType) and max_len < 1152:
            output_toks = 1
            prompt_toks = max(1, max_len - 1)
        elif not isinstance(prompt_toks, UnsetType) and isinstance(output_toks, UnsetType) and prompt_toks + 128 > max_len:
            output_toks = max(1, max_len - prompt_toks)
        elif isinstance(prompt_toks, UnsetType) and not isinstance(output_toks, UnsetType) and 1024 + output_toks > max_len:
            prompt_toks = max(1, max_len - output_toks)

    workload = WorkloadSpec(
        prompt_tokens=prompt_toks,
        output_tokens=output_toks,
        concurrency=_maybe_int(opts, "concurrency"),
        max_model_len=max_len,
        max_num_seqs=_maybe_int(opts, "max_num_seqs"),
        max_num_batched_tokens=_maybe_int(opts, "max_num_batched_tokens"),
        async_scheduling=_maybe_bool(opts, "async_scheduling"),
        role=role,
        ttft_slo_ms=_maybe_float(opts, "ttft_slo_ms"),
        pd_kv_transfer=pd_kv,
    )

    expert = ExpertOverrides(
        layers=_maybe_int(opts, "layers"),
        n_routed_experts=_maybe_int(opts, "n_routed_experts"),
        num_experts_per_tok=_maybe_int(opts, "num_experts_per_tok"),
        language_model_only=_maybe_bool(opts, "language_model_only"),
    )

    tier_raw = opts.get("admission_tier", opts.get("admission_mode"))
    tier = _admission_tier(tier_raw)
    if expert.has_structural_mutation and tier == "certified_shipping":
        tier = "structural_probe"

    return SimulationSpec(
        model=model,
        hardware=HardwareTarget(sku=sku, num_devices=num_devices),
        parallel=parallel,
        env=env,
        opt=opt,
        speculation=speculation,
        workload=workload,
        expert=expert,
        admission_tier=tier,
    )


def compose_clean_case(
    model: str,
    sku: str,
    *,
    options: Mapping[str, object] | None = None,
    **kwargs: object,
) -> Case:
    """Resolve a ``SimulationSpec`` and bridge it into a typed backend ``Case``."""
    spec = build_clean_spec(model, sku, options=options, **kwargs)
    enforce = spec.admission_tier == "certified_shipping"
    scenario = resolve_scenario(spec, enforce_production_admission=enforce)
    case = resolve_deployment(scenario).as_case()
    with _CACHE_LOCK:
        _SCENARIO_CACHE.appendleft((case, spec, scenario))
    return case


def _scenario_for_case(case: Case, request: StepRequest) -> ResolvedScenario:
    with _CACHE_LOCK:
        snapshot = tuple(_SCENARIO_CACHE)
    for cached_case, cached_spec, cached_scenario in snapshot:
        if cached_case == case:
            req_cert = request.admission_mode is SimulationAdmissionMode.CERTIFIED_SHIPPING
            if req_cert and cached_spec.admission_tier != "certified_shipping":
                spec = replace(cached_spec, admission_tier="certified_shipping")
                return resolve_scenario(spec, enforce_production_admission=True)
            return cached_scenario

    par = case.runtime.parallel
    dcp = par.dcp if par.dcp > 1 else par.cp
    sku = case.machine.sku or case.machine.name
    num_devices = max(1, len(case.machine.dies))
    quant_val = (
        case.model.quant.value.name
        if case.model.quant.present
        and case.model.quant.value.name
        and case.model.quant != load_model(case.model.name).quant
        else UNSET
    )
    kv_dt = (
        case.model.quant.value.kv_dtype
        if case.model.quant.present and case.model.quant.value.kv_dtype
        else UNSET
    )
    raw_cap = case.runtime.graph_capture_mode
    cap_mode: Maybe[GraphCaptureMode] = (
        "eager"
        if case.runtime.stack_context.raw_eager or raw_cap == "none"
        else _CAPTURE_MAP.get(raw_cap, UNSET)
    )
    is_cert = (
        request.admission_mode is SimulationAdmissionMode.CERTIFIED_SHIPPING
        and case.runtime.admission.stage_e_admission_mode == SimulationAdmissionMode.CERTIFIED_SHIPPING.value
    )
    tier: AdmissionTier = "certified_shipping" if is_cert else "structural_probe"
    sharding = case.runtime.sharding_overrides
    moe_comm_raw = sharding.moe_comm_mode
    moe_comm: Maybe[MoeCommModeKind] = _MOE_COMM_MAP.get(moe_comm_raw, UNSET)
    sp_in = case.runtime.speculative_input
    spec_method: Maybe[SpeculationMethod] = _SPEC_METHOD_MAP.get(sp_in.spec_method, UNSET)
    spec_obj = SpeculationSpec(
        method=spec_method,
        proposal_tokens=sp_in.num_speculative_tokens if sp_in.num_speculative_tokens > 0 else UNSET,
        acceptance_length=(
            case.runtime.mtp_acceptance_length.value
            if case.runtime.mtp_acceptance_length.present
            else UNSET
        ),
    )
    scoped_tp: Maybe[tuple[tuple[str, int], ...]] = UNSET
    if sharding.scoped_tp_config.present:
        cfg = sharding.scoped_tp_config.value
        pairs: list[tuple[str, int]] = []
        if cfg.lmhead_tp_size > 0:
            pairs.append(("lmhead_tp", cfg.lmhead_tp_size))
        if cfg.embed_tp_size > 0:
            pairs.append(("embedding_tp", cfg.embed_tp_size))
        if pairs:
            scoped_tp = tuple(sorted(pairs))
    role_raw = case.runtime.stack_context.deployment_role
    role: Maybe[WorkloadRole] = _ROLE_MAP.get(role_raw, UNSET)

    wl_reqs = case.workload.requests
    wl_prompt: Maybe[int] = wl_reqs[0].prompt_tokens if wl_reqs else UNSET
    wl_output: Maybe[int] = wl_reqs[0].output_tokens if wl_reqs else UNSET
    eff_max_len = max(2, case.runtime.max_model_len)
    if isinstance(wl_prompt, UnsetType) and isinstance(wl_output, UnsetType) and eff_max_len < 1152:
        wl_prompt, wl_output = max(1, eff_max_len - 1), 1
    elif not isinstance(wl_prompt, UnsetType) and not isinstance(wl_output, UnsetType):
        eff_max_len = max(eff_max_len, wl_prompt + wl_output)

    spec = SimulationSpec(
        model=case.model.name,
        hardware=HardwareTarget(sku=sku, num_devices=num_devices),
        parallel=ParallelSpec(
            tp=par.tp,
            dp=par.dp,
            ep=par.ep,
            pp=par.pp,
            pcp=par.pcp,
            dcp=dcp,
            sp=sharding.sp_enabled.value if sharding.sp_enabled.present else UNSET,
            pp_layer_partition=(
                case.runtime.pp_layer_partition.value
                if case.runtime.pp_layer_partition.present
                else UNSET
            ),
            scoped_tp=scoped_tp,
            shared_expert_dp=sharding.enable_shared_expert_dp,
        ),
        env=RuntimeEnv(
            stack=case.runtime.stack_impl if case.runtime.stack_impl else UNSET,
            stack_pin=case.runtime.stack_version if case.runtime.stack_version else UNSET,
        ),
        opt=OptimizationSpec(
            quant=quant_val,
            kv_cache_dtype=kv_dt,
            graph_capture=cap_mode,
            flashcomm1=sharding.enable_flashcomm1,
            multistream_shared_expert=case.runtime.multistream_overlap_shared_expert,
            moe_comm_mode=moe_comm,
        ),
        speculation=spec_obj,
        workload=WorkloadSpec(
            prompt_tokens=wl_prompt,
            output_tokens=wl_output,
            max_num_seqs=max(1, case.runtime.max_num_seqs),
            max_num_batched_tokens=max(1, case.runtime.max_num_batched_tokens),
            max_model_len=eff_max_len,
            role=role,
        ),
        expert=ExpertOverrides(
            layers=case.model.layers,
            n_routed_experts=case.model.num_experts if case.model.num_experts > 0 else UNSET,
            num_experts_per_tok=case.model.top_k if case.model.top_k > 0 else UNSET,
        ),
        admission_tier="structural_probe" if case.model.layers > 0 else tier,
    )
    return resolve_scenario(spec, enforce_production_admission=is_cert)


def _views_from_replica_sequences(
    request: StepRequest,
    *,
    scenario: ResolvedScenario,
) -> tuple[RequestView, ...]:
    """Synthesize replica-tagged ``RequestView`` items for explicit per-replica sequence counts."""
    assert isinstance(request.sequences, tuple)
    out: list[RequestView] = []
    prop = scenario.speculation.proposal_tokens
    for replica, count in enumerate(request.sequences):
        for idx in range(max(0, count)):
            req_id = f"r{replica}_req{idx}"
            if request.phase == "prefill":
                prompt_len = max(1, request.tokens, request.context)
                prefix_len = max(0, prompt_len - max(1, request.tokens))
                out.append(
                    RequestView.create(
                        request_id=req_id,
                        q_len=max(1, request.tokens),
                        context=prefix_len,
                        samples=True,
                        phase="prefill",
                        prompt_tokens=prompt_len,
                        prefix_tokens=prefix_len,
                        draft_verify=False,
                        draft_prepare=False,
                    )
                )
            elif request.phase == "denoise_step":
                out.append(
                    RequestView.create(
                        request_id=req_id,
                        q_len=max(1, request.tokens),
                        context=0,
                        samples=False,
                        phase="denoise_step",
                        draft_verify=False,
                        draft_prepare=False,
                    )
                )
            elif prop > 0 and request.tokens > 1:
                out.append(
                    RequestView.create(
                        request_id=req_id,
                        q_len=1,
                        context=max(1, request.context),
                        samples=True,
                        phase="decode",
                        semantic_phase="verify",
                        execution_mode="verify",
                        draft_verify=True,
                        draft_proposal_tokens=prop,
                    )
                )
            else:
                out.append(
                    RequestView.create(
                        request_id=req_id,
                        q_len=1,
                        context=max(1, request.context),
                        samples=True,
                        phase="decode",
                        draft_verify=prop > 0,
                        draft_proposal_tokens=prop,
                    )
                )
    return tuple(out)


def step_request_to_workload(
    request: StepRequest,
    *,
    scenario: ResolvedScenario,
) -> StepWorkloadRequest:
    """Convert a backend ``StepRequest`` into a clean-sheet ``StepWorkloadRequest``."""
    views = request.requests
    if not views and request.requests_by_replica:
        views = tuple(v for _, group in request.requests_by_replica for v in group)
    if not views and isinstance(request.sequences, tuple) and len(request.sequences) > 1:
        views = _views_from_replica_sequences(request, scenario=scenario)
    seqs = (
        len(views)
        if views
        else (request.sequences if isinstance(request.sequences, int) else sum(request.sequences))
    )
    bs = max(1, seqs)
    req_tokens = max((v.q_len for v in views), default=request.tokens)
    req_ctx = max((v.context for v in views), default=request.context)

    if request.phase == "prefill":
        prompt_len = max(1, req_tokens, req_ctx)
        prefix_len = max(0, prompt_len - max(1, req_tokens))
        return PrefillRequest(
            bs=bs,
            prompt_len=prompt_len,
            prefix_len=prefix_len,
            request_views=views,
        )
    if request.phase == "denoise_step":
        return DenoiseRequest(bs=bs, latent_tokens=max(1, req_tokens), request_views=views)
    prop = scenario.speculation.proposal_tokens
    if prop > 0 and req_tokens > 1:
        return VerifyRequest(
            bs=bs,
            ctx=max(1, req_ctx),
            proposal_tokens=prop,
            request_views=views,
        )
    return DecodeRequest(bs=bs, ctx=max(1, req_ctx), request_views=views)


def compile_clean_compiled_step(
    case: Case,
    request: StepRequest,
    *,
    evaluate: bool = False,
    kv_pool_num_blocks: int | None = None,
) -> FrontendCompiledStep:
    """Compile (and optionally Engine-evaluate) a ``(Case, StepRequest)`` via clean-sheet L0..L5."""
    scenario = _scenario_for_case(case, request)
    workload_req = step_request_to_workload(request, scenario=scenario)
    step: ResolvedStep = resolve_step(scenario, workload_req)
    return admit_and_compile_step(step, kv_pool_num_blocks=kv_pool_num_blocks, evaluate=evaluate)


def compile_clean_step(
    case: Case,
    request: StepRequest,
    *,
    kv_pool_num_blocks: int | None = None,
) -> tuple[CanonicalOriginSpine, ResolvedStepEnvironment, LogicalModelGraph, PhysicalKernelPlan]:
    """Clean-sheet replacement for ``compile_origin_step(case, request)``."""
    compiled = compile_clean_compiled_step(
        case,
        request,
        evaluate=False,
        kv_pool_num_blocks=kv_pool_num_blocks,
    )
    built_graph = compiled.build_result
    spine = CanonicalOriginSpine.from_deployment(
        built_graph.deployment, deployment_primitives(built_graph.step.scenario), resource_fusion=False,
    )
    return spine, compiled.environment, compiled.verified_program.graph, compiled.physical_plan


def evaluate_clean_origin_step(
    spine: CanonicalOriginSpine,
    plan: PhysicalKernelPlan,
    request: StepRequest,
    options: ReplayOptions | None = None,
) -> EvaluatedOriginReceipt:
    """Clean-sheet replacement for ``evaluate_origin_step(spine, plan, request, options)``."""
    del options
    return spine.evaluate(plan, scope=request.scope)


def evaluate_clean_step(
    case: Case,
    request: StepRequest,
    *,
    primitive_table: PrimitiveTable | None = None,
    accel_status_out: dict[str, object] | None = None,
) -> OriginStepEvaluation:
    """Clean-sheet replacement for ``evaluate_step(case, request)`` returning ``OriginStepEvaluation``."""
    compiled: FrontendCompiledStep | None = None
    transport_proj: OriginTransportProjection | None = None
    with _CACHE_LOCK:
        for cached_case, cached_req, cached_compiled, cached_transport in _COMPILED_STEP_CACHE:
            if cached_case == case and cached_req == request:
                compiled = cached_compiled
                transport_proj = cached_transport
                break
    if compiled is None or transport_proj is None:
        scenario = _scenario_for_case(case, request)
        workload_req = step_request_to_workload(request, scenario=scenario)
        step = resolve_step(scenario, workload_req)
        compiled = compile_logical_step(step)
        transport_proj = project_origin_transport(
            compiled.build_result.deployment.as_case(),
            compiled.physical_plan,
            compiled.verified_program.graph.nodes_by_rank,
        )
        with _CACHE_LOCK:
            _COMPILED_STEP_CACHE.appendleft((case, request, compiled, transport_proj))
    built_graph = compiled.build_result
    table = primitive_table if primitive_table is not None else deployment_primitives(built_graph.step.scenario)
    table_slot = (
        Slot.of(table)
        if table.sku == built_graph.deployment.contract.hardware.sku
        else EMPTY_SLOT
    )
    spine = CanonicalOriginSpine(built_graph.deployment, primitive_table=table_slot, resource_fusion=False)
    accel_observer = (
        Slot.of(lambda status: accel_status_out.update(status))
        if accel_status_out is not None
        else EMPTY_SLOT
    )
    receipt = spine.evaluate(
        compiled.physical_plan,
        scope=built_graph.request.scope,
        reuse_periodic_lowering=True,
        accel_observer=accel_observer,
    )
    return project_origin_step(
        built_graph.deployment.as_case(),
        built_graph.request,
        compiled.environment,
        compiled.physical_plan,
        receipt,
        primitive_table=table,
        logical_nodes=compiled.verified_program.graph.nodes_by_rank,
        transport_projection=Slot.of(transport_proj),
    )


def _clock_category(kernel: EvaluatedKernelReceipt) -> str:
    bound = (kernel.bound_type or "").lower()
    if kernel.link_bytes > 0 or "link" in bound or "comm" in bound:
        return "comm"
    if kernel.host_dma_bytes > 0 or "host" in bound or "h2d" in bound:
        return "host_dma"
    if "cube" in bound or "compute" in bound or bound == "aic":
        return "cube"
    if "vec" in bound or bound == "aiv":
        return "vector"
    if "hbm" in bound or "mem" in bound:
        return "hbm"
    return "other"


def clean_origin_exposed_clocks(evaluation: OriginStepEvaluation) -> AdditiveClocks:
    """Compute exact additive exposed clocks for a real evaluated ``OriginStepEvaluation``."""
    receipt = evaluation.evaluated_origin
    span_ns = receipt.summary.step_span_ns or round(receipt.summary.step_span_us * NS_PER_US)
    intervals: list[ClockInterval] = []
    seen: set[str] = set()
    for idx, k in enumerate(receipt.kernels):
        start_ns = k.start_ns if k.start_ns > 0 or k.end_ns > 0 else round(k.start_us * NS_PER_US)
        end_ns = (
            k.end_ns
            if k.end_ns > start_ns
            else start_ns + max(0, k.duration_ns or round(k.duration_us * NS_PER_US))
        )
        if end_ns <= start_ns:
            continue
        lane = f"d{k.occurrence_key[2]}:s{k.stream_id}"
        occ_key = f"kernel:{k.occurrence_key[0]}:{k.occurrence_key[1]}:{k.occurrence_key[2]}:{k.occurrence_key[3]}"
        occ_name = f"{occ_key}#{idx}" if occ_key in seen else occ_key
        seen.add(occ_name)
        intervals.append(
            ClockInterval(
                occurrence=occ_name,
                lane=lane,
                category=_clock_category(k),
                start_ns=min(start_ns, span_ns),
                end_ns=min(end_ns, span_ns),
            )
        )
    return ExposedClocks.attribute(tuple(intervals), start_ns=0, terminal_ns=span_ns)


__all__ = [
    "build_clean_spec",
    "clean_origin_exposed_clocks",
    "compile_clean_compiled_step",
    "compile_clean_step",
    "compose_clean_case",
    "evaluate_clean_origin_step",
    "evaluate_clean_step",
    "step_request_to_workload",
]
